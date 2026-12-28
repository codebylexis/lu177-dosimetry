"""
simulation.py
=============
Core biokinetic model and baseline Monte Carlo dosimetry estimator
for Lu-177 DOTATATE targeted radionuclide therapy.

Physical model
--------------
Organ time-activity curves follow a bi-exponential model:
    A(t) = A_fast * exp(-lambda_fast * t) + A_slow * exp(-lambda_slow * t)

Absorbed dose is computed via the MIRD formula:
    D = S * cumulated_activity * administered_activity

A treatment course is 4 cycles of 7.4 GBq (29.6 GBq cumulative), the
FDA-approved schedule. Absorbed doses accumulate across the course, and the
kidney tolerance limit applies to that cumulative dose, not to one cycle.

Calibration
-----------
Amplitudes are set so the simulated population *mean* dose reproduces the
NETTER-1 dosimetry reported in the FDA label and in Bodei et al. (2025):
kidneys 19.4, spleen 25.1, liver 8.9 and red marrow 1.0 Gy per 29.6 GBq
course. The distinction matters: the published figures are averages over
patients, and because dose is a convex function of the sampled parameters,
the average dose exceeds the dose of a patient with average parameters by
about 10%. Matching the latter would overstate population dose by that much.
Use expected_dose() for the population mean and compute_reference_doses()
for the dose at mean parameters; they are not the same number.

The tumor is calibrated differently, to a published *median* lesion dose
(Hebert et al. 2024), so compute_reference_doses() is the right comparison
there: a median is approximately preserved under the transform from
parameters to dose, while a mean is not. Only approximately, because each
dose combines several random parameters rather than transforming just one.

Sources are cited per constant below.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple


# ---------------------------------------------------------------------------
# Organ biokinetic parameters and S-values
# ---------------------------------------------------------------------------

@dataclass
class OrganParams:
    """Biokinetic parameters and dosimetric constants for one organ."""
    A_fast:     float   # fast-component amplitude (fraction of injected activity)
    lam_fast:   float   # fast-component clearance rate (h^-1)
    A_slow:     float   # slow-component amplitude (fraction of injected activity)
    lam_slow:   float   # slow-component clearance rate (h^-1)
    mass_g:     float   # organ mass (grams)
    S_value:    float   # MIRD S-value (Gy per MBq·h)


# Lu-177 physical decay: half-life 6.647 d. No effective clearance rate can
# be slower than this, because activity cannot leave an organ more slowly
# than it decays.
LU177_HALFLIFE_H  = 6.647 * 24
LU177_DECAY_RATE  = np.log(2) / LU177_HALFLIFE_H   # 0.00434 /h

# Slow-component effective half-lives, median over patients, from
# Hanscheid et al. (2018) J Nucl Med 59(1):75-81: kidneys 51 h, liver 67 h,
# spleen 68 h, tumor 77 h. Red marrow follows the late blood phase (~26 h,
# Sandstrom et al. 2013). The fast component is early vascular washout.
# Amplitudes are then set so the simulated population mean reproduces the
# NETTER-1 dosimetry for kidneys, liver, spleen and red marrow (FDA label
# Table 3; Bodei et al. 2025, J Nucl Med 66:449-456), and so the simulated
# median lesion dose is the published 32 Gy per cycle (Hebert et al. 2024,
# J Nucl Med 65:923-930).
# S-values are IDAC-Dose 2.1 adult-male self-dose values as tabulated by the
# EANM (Sjogreen Gleisner et al. 2022, Eur J Nucl Med Mol Imaging 49:1778),
# converted from mGy/(MBq*h); the tumor uses local energy deposition over a
# 20 g lesion (0.0853 mJ/(MBq*h) per gram of tissue).
ORGAN_PARAMS: Dict[str, OrganParams] = {
    "Tumor":      OrganParams(0.0105, 0.1733, 0.0086, 0.00900,   20.0, 4.27e-3),
    "Kidneys":    OrganParams(0.0404, 0.1733, 0.0365, 0.01359,  422.0, 2.04e-4),
    "Liver":      OrganParams(0.0502, 0.1733, 0.0720, 0.01035, 2360.0, 3.76e-5),
    "Spleen":     OrganParams(0.0177, 0.1733, 0.0198, 0.01019,  228.4, 3.77e-4),
    "Red Marrow": OrganParams(0.0284, 0.4621, 0.0218, 0.02666, 1394.0, 3.49e-5),
}

# Clinical constants
STANDARD_ACTIVITY_GBQ = 7.4    # GBq per cycle (FDA-approved dose)
N_CYCLES_STANDARD     = 4      # cycles in a standard course
STANDARD_COURSE_GBQ   = STANDARD_ACTIVITY_GBQ * N_CYCLES_STANDARD   # 29.6 GBq

# Cumulative kidney tolerance for the whole course, not for one cycle. Used as
# the stopping rule in the 200-patient dosimetry-guided study of
# Garske-Roman et al. (2018), Eur J Nucl Med Mol Imaging 45:970-988, and
# consistent with the QUANTEC external-beam limit (Dawson et al. 2010).
KIDNEY_TOLERANCE_GY   = 23.0

# Cumulative lesion dose above which every lesion was controlled (no volume
# increase > 20%) in Hebert et al. (2024), J Nucl Med 65(6):923-930.
TUMOR_MIN_GY          = 95.0

# Inter-patient spread of the slow-component amplitude. Calibrated so the
# simulated kidney dose has CV ~0.44, matching the NETTER-1 label
# (0.295/0.654 = 45%); Sandstrom et al. (2013) quartiles imply ~32%.
INTER_PATIENT_CV      = 0.40

# Uncertainty of a patient's kidney dose per GBq as estimated from clinical
# imaging, used to keep individualized dosing from assuming perfect knowledge.
# Single-time-point methods deviate from full dosimetry by roughly -9% to +17%
# (Hanscheid et al. 2018); 10% is a representative 1-sigma value.
DOSIMETRY_UNCERTAINTY_CV = 0.10


# ---------------------------------------------------------------------------
# Core physics functions
# ---------------------------------------------------------------------------

def time_activity_curve(
    t: np.ndarray,
    A_fast: float, lam_fast: float,
    A_slow: float, lam_slow: float,
) -> np.ndarray:
    """
    Bi-exponential time-activity curve.

    Parameters
    ----------
    t        : array of time points (hours post-injection)
    A_fast   : fast-component amplitude (fraction of injected activity)
    lam_fast : fast-component clearance rate (h^-1)
    A_slow   : slow-component amplitude (fraction of injected activity)
    lam_slow : slow-component clearance rate (h^-1)

    Returns
    -------
    A(t) : fractional activity remaining in organ at each time point
    """
    return A_fast * np.exp(-lam_fast * t) + A_slow * np.exp(-lam_slow * t)


def cumulated_activity(
    A_fast: float, lam_fast: float,
    A_slow: float, lam_slow: float,
) -> float:
    """
    Analytical residence time (cumulated activity).

    Integral of A(t) from 0 to infinity:
        = A_fast / lam_fast + A_slow / lam_slow

    Units: h * (fraction of injected activity)
    """
    return A_fast / lam_fast + A_slow / lam_slow


def absorbed_dose(
    A_fast: float, lam_fast: float,
    A_slow: float, lam_slow: float,
    S_value: float,
    activity_GBq: float = STANDARD_COURSE_GBQ,
) -> float:
    """
    MIRD absorbed dose formula.

    D = S * cumulated_activity * administered_activity

    Parameters
    ----------
    S_value      : organ S-value (Gy per MBq·h)
    activity_GBq : administered activity in GBq (converted to MBq internally)

    Returns
    -------
    Absorbed dose in Gray (Gy)
    """
    ca = cumulated_activity(A_fast, lam_fast, A_slow, lam_slow)
    return S_value * ca * activity_GBq * 1000  # 1000: GBq -> MBq


# ---------------------------------------------------------------------------
# Reference doses (zero inter-patient variability)
# ---------------------------------------------------------------------------

def compute_reference_doses(
    activity_GBq: float = STANDARD_COURSE_GBQ,
) -> Dict[str, float]:
    """
    Compute absorbed dose for each organ at population-mean parameters.
    Because log-normal variability raises the mean, these sit about 10% below
    the population-average dose; see expected_dose() for that value. They are
    the right comparison for a published median, not a published mean.

    Returns
    -------
    dict mapping organ name -> absorbed dose in Gy
    """
    return {
        organ: absorbed_dose(
            p.A_fast, p.lam_fast, p.A_slow, p.lam_slow,
            p.S_value, activity_GBq,
        )
        for organ, p in ORGAN_PARAMS.items()
    }


def expected_dose(
    organ: str = "Kidneys",
    activity_GBq: float = STANDARD_COURSE_GBQ,
    cv: float = INTER_PATIENT_CV,
) -> float:
    """
    Exact population-average absorbed dose under log-normal variability.

    This is the value every Monte Carlo estimator converges to, so it is the
    ground truth for measuring estimator error, and it is what a published
    mean absorbed dose should be compared against. It uses the log-normal
    mean E[exp(sigma * Z)] = exp(sigma^2 / 2) for each sampled parameter.

    Returns
    -------
    Mean absorbed dose in Gy
    """
    p = ORGAN_PARAMS[organ]
    fast = p.A_fast / p.lam_fast * np.exp((0.8 * cv)**2 / 2)
    slow = p.A_slow / p.lam_slow * np.exp((cv**2 + (0.5 * cv)**2) / 2)
    return float(p.S_value * (fast + slow) * activity_GBq * 1000)


# ---------------------------------------------------------------------------
# Naive Monte Carlo dosimetry estimator
# ---------------------------------------------------------------------------

def sample_patient_doses(
    n: int,
    organ: str = "Kidneys",
    activity_GBq: float = STANDARD_COURSE_GBQ,
    cv: float = INTER_PATIENT_CV,
    seed: int = None,
) -> np.ndarray:
    """
    Simulate n patients with log-normal inter-patient biokinetic variability.

    Each patient's absorbed dose is computed from individually sampled
    TAC parameters. Log-normal variability is a standard assumption for
    positive biological quantities (Sandstrom et al. 2013).

    Parameters
    ----------
    n           : number of simulated patients
    organ       : organ name (key in ORGAN_PARAMS)
    activity_GBq: administered activity in GBq
    cv          : coefficient of variation for inter-patient variability
    seed        : random seed for reproducibility

    Returns
    -------
    doses : array of shape (n,) — absorbed dose per patient in Gy
    """
    rng = np.random.default_rng(seed)

    p = ORGAN_PARAMS[organ]

    # Log-normal variability: multiply each parameter by exp(sigma * Z)
    # where sigma ~ cv for small cv (exact for log-normal)
    A_slow_s  = p.A_slow  * rng.lognormal(0, cv,        n)
    lam_slow_s = p.lam_slow * rng.lognormal(0, cv * 0.5, n)
    A_fast_s  = p.A_fast  * rng.lognormal(0, cv * 0.8,  n)

    ca    = A_fast_s / p.lam_fast + A_slow_s / lam_slow_s
    doses = p.S_value * ca * activity_GBq * 1000

    return doses


def naive_mc_dose(
    n: int,
    organ: str = "Kidneys",
    activity_GBq: float = STANDARD_COURSE_GBQ,
    cv: float = INTER_PATIENT_CV,
    seed: int = None,
) -> Tuple[float, float]:
    """
    Naive Monte Carlo mean absorbed dose estimator.

    Returns
    -------
    (estimate, standard_error) in Gy
    """
    doses = sample_patient_doses(n, organ, activity_GBq, cv, seed)
    return float(np.mean(doses)), float(np.std(doses) / np.sqrt(n))


# ---------------------------------------------------------------------------
# Convergence experiment
# ---------------------------------------------------------------------------

def convergence_experiment(
    sample_sizes: np.ndarray = None,
    organ: str = "Kidneys",
    n_trials: int = 80,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Run convergence experiment: measure MC error vs. sample size.

    Returns
    -------
    dict with keys: 'sample_sizes', 'errors', 'stds', 'theory'
    """
    if sample_sizes is None:
        sample_sizes = np.logspace(1, 4.5, 35).astype(int)

    rng = np.random.default_rng(seed)
    true_dose = expected_dose(organ)
    errors, stds = [], []

    for n in sample_sizes:
        trials = [naive_mc_dose(n, organ, seed=int(rng.integers(1 << 31)))[0] for _ in range(n_trials)]
        errors.append(abs(np.mean(trials) - true_dose))
        stds.append(np.std(trials))

    stds = np.array(stds)
    mid  = len(sample_sizes) // 2
    theory = stds[mid] * np.sqrt(sample_sizes[mid]) / np.sqrt(sample_sizes)

    return {
        "sample_sizes": sample_sizes,
        "errors":  np.array(errors),
        "stds":    stds,
        "theory":  theory,
        "true_dose": true_dose,
    }


if __name__ == "__main__":
    # Published NETTER-1 means, for comparison with the simulated mean.
    label = {"Kidneys": 19.4, "Spleen": 25.1, "Liver": 8.9, "Red Marrow": 1.0}
    print(f"Absorbed doses for a {STANDARD_COURSE_GBQ:.1f} GBq course "
          f"({N_CYCLES_STANDARD} x {STANDARD_ACTIVITY_GBQ} GBq):")
    print(f"  {'organ':<13}{'at mean params':>16}{'population mean':>18}{'published':>12}")
    print("-" * 61)
    for organ, at_mean in compute_reference_doses().items():
        ref = f"{label[organ]:10.1f}" if organ in label else "         -"
        print(f"  {organ:<13}{at_mean:12.2f} Gy{expected_dose(organ):14.2f} Gy{ref}")
    print(f"\n  Kidney tolerance over the course: {KIDNEY_TOLERANCE_GY} Gy "
          f"(the mean patient is under it; the spread is the problem)")

    print("\nNaive MC estimate (n=5000, kidneys):")
    est, se = naive_mc_dose(5000, seed=42)
    print(f"  {est:.4f} +/- {se:.4f} Gy  (true mean: {expected_dose('Kidneys'):.4f} Gy)")
