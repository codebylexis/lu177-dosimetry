"""
population_analysis.py
======================
Population-level dosimetry simulation comparing standard vs.
MC-informed individualized Lu-177 DOTATATE dosing strategies.

Central question
----------------
Given the inter-patient spread in biokinetic clearance, what fraction of
patients receiving the standard 4 x 7.4 GBq course exceed the 23 Gy
cumulative kidney tolerance limit? And how much does MC-informed
individualized dosing help?

Dosing strategies
-----------------
Standard      : the fixed 29.6 GBq course (4 cycles of 7.4 GBq) for everyone
Individualized: prescribe the course activity that delivers target_kidney_Gy
                to each patient's kidneys, clipped to 1-9 cycles. This mirrors
                Garske-Roman et al. (2018), who gave cycles until the kidney
                dose reached its limit. The per-patient dose rate is known
                only from imaging, so it carries DOSIMETRY_UNCERTAINTY_CV
                error: the strategy is informed, not clairvoyant.

Patient outcomes
----------------
Each patient is classified into exactly one of three categories, on the
cumulative dose delivered over the whole course:
  Optimal        : kidney dose <= tolerance AND tumor dose >= tumoricidal min
  Kidney toxicity: kidney dose > tolerance
  Under-treatment: kidney dose <= tolerance AND tumor dose < tumoricidal min

Performance
-----------
The simulation is vectorized with NumPy and runs in a single process by
default, which is fastest at typical cohort sizes. Pass n_workers > 1 to split
the cohort across processes with multiprocessing.Pool. The chunk seeds depend
on n_workers, so results are reproducible for a fixed seed and n_workers.
"""

import numpy as np
import multiprocessing as mp
import time
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

from simulation import (
    ORGAN_PARAMS, STANDARD_ACTIVITY_GBQ, STANDARD_COURSE_GBQ,
    KIDNEY_TOLERANCE_GY, TUMOR_MIN_GY, INTER_PATIENT_CV,
    DOSIMETRY_UNCERTAINTY_CV,
)


# ---------------------------------------------------------------------------
# Clinical activity range
# ---------------------------------------------------------------------------

# Course activity bounds: 1 to 9 cycles of 7.4 GBq. Garske-Roman et al. (2018)
# delivered 3 to 9 cycles under a dosimetry-guided protocol.
ACTIVITY_MIN_GBQ = STANDARD_ACTIVITY_GBQ * 1    #  7.4 GBq
ACTIVITY_MAX_GBQ = STANDARD_ACTIVITY_GBQ * 9    # 66.6 GBq
TARGET_KIDNEY_GY = 20.0   # individualized target, 3 Gy below the 23 Gy limit


# ---------------------------------------------------------------------------
# Per-worker simulation functions (must be module-level for pickle)
# ---------------------------------------------------------------------------

def _simulate_standard_chunk(args: Tuple) -> Dict[str, np.ndarray]:
    """
    Simulate one chunk of the patient population under standard dosing.

    Parameters
    ----------
    args : (n_chunk, activity_GBq, cv, seed)
        activity_GBq is the cumulative activity over the whole course.
    """
    n_chunk, activity_GBq, cv, seed = args
    rng = np.random.default_rng(seed)

    doses = {}
    for organ, p in ORGAN_PARAMS.items():
        A_slow_s   = p.A_slow   * rng.lognormal(0, cv,        n_chunk)
        lam_slow_s = p.lam_slow * rng.lognormal(0, cv * 0.5,  n_chunk)
        A_fast_s   = p.A_fast   * rng.lognormal(0, cv * 0.8,  n_chunk)
        ca         = A_fast_s / p.lam_fast + A_slow_s / lam_slow_s
        doses[organ] = p.S_value * ca * activity_GBq * 1000
    return doses


def _simulate_individualized_chunk(args: Tuple) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate one chunk under individualized dosing.

    Parameters
    ----------
    The prescribed activity is based on the kidney dose rate as *estimated*
    from imaging, which carries dosimetry_cv relative error; the dose actually
    delivered follows the patient's true biology.

    Parameters
    ----------
    args : (n_chunk, target_kidney_Gy, cv, activity_min, activity_max,
            dosimetry_cv, seed)
    """
    (n_chunk, target_kidney_Gy, cv, activity_min, activity_max,
     dosimetry_cv, seed) = args
    rng = np.random.default_rng(seed)

    pk = ORGAN_PARAMS["Kidneys"]
    pt = ORGAN_PARAMS["Tumor"]

    A_slow_k   = pk.A_slow   * rng.lognormal(0, cv,        n_chunk)
    lam_slow_k = pk.lam_slow * rng.lognormal(0, cv * 0.5,  n_chunk)
    A_fast_k   = pk.A_fast   * rng.lognormal(0, cv * 0.8,  n_chunk)
    ca_k       = A_fast_k / pk.lam_fast + A_slow_k / lam_slow_k

    # Dose per GBq as measured for this patient, then the prescription.
    dose_per_GBq_true = pk.S_value * ca_k * 1000
    dose_per_GBq_est  = dose_per_GBq_true * rng.lognormal(0, dosimetry_cv, n_chunk)
    activities = np.clip(target_kidney_Gy / dose_per_GBq_est,
                         activity_min, activity_max)

    kidney_doses = dose_per_GBq_true * activities

    A_slow_t   = pt.A_slow   * rng.lognormal(0, cv,        n_chunk)
    lam_slow_t = pt.lam_slow * rng.lognormal(0, cv * 0.5,  n_chunk)
    A_fast_t   = pt.A_fast   * rng.lognormal(0, cv * 0.8,  n_chunk)
    ca_t       = A_fast_t / pt.lam_fast + A_slow_t / lam_slow_t
    tumor_doses = pt.S_value * ca_t * activities * 1000

    return kidney_doses, tumor_doses, activities


# ---------------------------------------------------------------------------
# Chunk partitioning utility
# ---------------------------------------------------------------------------

def _make_chunks(n: int, n_workers: int, base_seed: int) -> list:
    """
    Partition n patients into n_workers chunks with independent seeds.

    Each chunk gets a deterministic seed derived from base_seed so that
    results are reproducible regardless of worker scheduling order.
    """
    chunk_size = n // n_workers
    remainder  = n % n_workers
    chunks = []
    for i in range(n_workers):
        size = chunk_size + (1 if i < remainder else 0)
        chunks.append((size, base_seed + i * 1000))
    return chunks


# ---------------------------------------------------------------------------
# Parallel population simulation
# ---------------------------------------------------------------------------

def simulate_population(
    n: int,
    activity_GBq: float = STANDARD_COURSE_GBQ,
    cv: float = INTER_PATIENT_CV,
    seed: int = 42,
    n_workers: Optional[int] = 1,
) -> Dict[str, np.ndarray]:
    """
    Simulate absorbed doses for n patients at a fixed course activity.

    The patient cohort is partitioned into n_workers chunks, simulated in
    parallel with multiprocessing.Pool when n_workers > 1. Each chunk receives an
    independent RNG seed derived from the base seed, ensuring full
    reproducibility regardless of worker scheduling order.

    Parameters
    ----------
    n            : number of simulated patients
    activity_GBq : cumulative course activity in GBq (same for all patients)
    cv           : inter-patient coefficient of variation
    seed         : base random seed for reproducibility
    n_workers    : number of parallel workers (default: 1, no process pool)

    Returns
    -------
    dict mapping organ name -> array of shape (n,) absorbed doses in Gy
    """
    if n_workers is None:
        n_workers = 1
    n_workers = min(n_workers, n)

    chunks = _make_chunks(n, n_workers, seed)
    args   = [(size, activity_GBq, cv, s) for size, s in chunks]

    if n_workers == 1:
        results = [_simulate_standard_chunk(args[0])]
    else:
        with mp.Pool(processes=n_workers) as pool:
            results = pool.map(_simulate_standard_chunk, args)

    doses = {organ: np.concatenate([r[organ] for r in results])
             for organ in ORGAN_PARAMS}
    return doses


def simulate_individualized(
    n: int,
    target_kidney_Gy: float = TARGET_KIDNEY_GY,
    cv: float = INTER_PATIENT_CV,
    activity_min: float = ACTIVITY_MIN_GBQ,
    activity_max: float = ACTIVITY_MAX_GBQ,
    dosimetry_cv: float = DOSIMETRY_UNCERTAINTY_CV,
    seed: int = 42,
    n_workers: Optional[int] = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate individualized dosing: for each patient, solve for the course
    activity that delivers target_kidney_Gy to the kidneys.

    From D = S * CA * A  =>  A = target / (S * CA), with S * CA estimated
    from imaging rather than known exactly.

    Activity is clipped to the clinical feasibility range [activity_min, activity_max].
    Runs in-process unless n_workers > 1.

    Parameters
    ----------
    n                : number of simulated patients
    target_kidney_Gy : target kidney absorbed dose (Gy)
    activity_min/max : course activity bounds (GBq)
    dosimetry_cv     : relative error of the imaging-based dose estimate
    seed             : base random seed
    n_workers        : number of parallel workers (default: 1, no process pool)

    Returns
    -------
    (kidney_doses, tumor_doses, activities) each of shape (n,)
    """
    if n_workers is None:
        n_workers = 1
    n_workers = min(n_workers, n)

    chunks = _make_chunks(n, n_workers, seed)
    args   = [(size, target_kidney_Gy, cv, activity_min, activity_max,
               dosimetry_cv, s) for size, s in chunks]

    if n_workers == 1:
        results = [_simulate_individualized_chunk(args[0])]
    else:
        with mp.Pool(processes=n_workers) as pool:
            results = pool.map(_simulate_individualized_chunk, args)

    kidney_doses = np.concatenate([r[0] for r in results])
    tumor_doses  = np.concatenate([r[1] for r in results])
    activities   = np.concatenate([r[2] for r in results])

    return kidney_doses, tumor_doses, activities


# ---------------------------------------------------------------------------
# Outcome classification
# ---------------------------------------------------------------------------

@dataclass
class PopulationOutcomes:
    """Outcome masks and summary statistics for a simulated population."""
    kidney_doses:   np.ndarray
    tumor_doses:    np.ndarray
    n_patients:     int

    # Boolean masks
    optimal:         np.ndarray
    kidney_toxicity: np.ndarray
    under_treatment: np.ndarray

    # Summary rates
    p_optimal:          float
    p_kidney_toxicity:  float
    p_under_treatment:  float

    mean_kidney_dose:   float
    mean_tumor_dose:    float
    mean_activity_GBq:  float = 0.0


def classify_outcomes(
    kidney_doses: np.ndarray,
    tumor_doses: np.ndarray,
    kidney_limit: float = KIDNEY_TOLERANCE_GY,
    tumor_min: float = TUMOR_MIN_GY,
    activities: Optional[np.ndarray] = None,
) -> PopulationOutcomes:
    """
    Classify each patient into one of three mutually exclusive outcome categories.

    Parameters
    ----------
    kidney_doses : array of kidney absorbed doses (Gy)
    tumor_doses  : array of tumor absorbed doses (Gy)
    kidney_limit : QUANTEC mean kidney dose tolerance (Gy)
    tumor_min    : minimum tumoricidal dose threshold (Gy)
    activities   : course activity per patient (GBq), for reporting only

    Returns
    -------
    PopulationOutcomes dataclass
    """
    kidney_ok = kidney_doses <= kidney_limit
    tumor_ok  = tumor_doses  >= tumor_min
    n = len(kidney_doses)

    optimal         = kidney_ok & tumor_ok
    kidney_toxicity = ~kidney_ok
    under_treatment = kidney_ok & ~tumor_ok

    return PopulationOutcomes(
        kidney_doses      = kidney_doses,
        tumor_doses       = tumor_doses,
        n_patients        = n,
        optimal           = optimal,
        kidney_toxicity   = kidney_toxicity,
        under_treatment   = under_treatment,
        p_optimal         = float(optimal.mean()),
        p_kidney_toxicity = float(kidney_toxicity.mean()),
        p_under_treatment = float(under_treatment.mean()),
        mean_kidney_dose  = float(kidney_doses.mean()),
        mean_tumor_dose   = float(tumor_doses.mean()),
        mean_activity_GBq = float(np.mean(activities)) if activities is not None
                            else STANDARD_COURSE_GBQ,
    )


# ---------------------------------------------------------------------------
# Full population comparison
# ---------------------------------------------------------------------------

@dataclass
class ComparisonResult:
    standard:       PopulationOutcomes
    individualized: PopulationOutcomes
    n_patients:     int
    wall_time_s:    float = 0.0


def compare_dosing_strategies(
    n: int = 8_000,
    cv: float = INTER_PATIENT_CV,
    target_kidney_Gy: float = TARGET_KIDNEY_GY,
    seed: int = 42,
    n_workers: Optional[int] = 1,
) -> ComparisonResult:
    """
    Simulate n patients under both dosing strategies and compare outcomes.

    Runs in a single process by default.

    Parameters
    ----------
    n                : number of simulated patients
    cv               : inter-patient coefficient of variation
    target_kidney_Gy : kidney dose target for individualized strategy
    seed             : random seed
    n_workers        : number of parallel workers (default: 1, no process pool)

    Returns
    -------
    ComparisonResult with outcomes for both strategies and wall-clock time
    """
    t0 = time.perf_counter()

    std_doses = simulate_population(n, STANDARD_COURSE_GBQ, cv, seed, n_workers)
    std_out   = classify_outcomes(std_doses["Kidneys"], std_doses["Tumor"])

    k_ind, t_ind, a_ind = simulate_individualized(
        n, target_kidney_Gy, cv, seed=seed, n_workers=n_workers
    )
    ind_out = classify_outcomes(k_ind, t_ind, activities=a_ind)

    wall_time = time.perf_counter() - t0

    return ComparisonResult(
        standard       = std_out,
        individualized = ind_out,
        n_patients     = n,
        wall_time_s    = wall_time,
    )


def print_comparison(result: ComparisonResult) -> None:
    """Pretty-print the comparison summary."""
    s, i = result.standard, result.individualized
    print(f"Population Safety Summary (n = {result.n_patients:,} patients, "
          f"{result.wall_time_s:.2f}s)")
    print("=" * 66)
    print(f"{'Metric':<30} {'Standard':>12} {'Individualized':>14}")
    print("-" * 66)
    print(f"{'Mean course activity (GBq)':<30} {STANDARD_COURSE_GBQ:>12.1f} {i.mean_activity_GBq:>14.1f}")
    print(f"{'Mean kidney dose (Gy)':<30} {s.mean_kidney_dose:>12.1f} {i.mean_kidney_dose:>14.1f}")
    print(f"{'Mean tumor dose (Gy)':<30} {s.mean_tumor_dose:>12.1f} {i.mean_tumor_dose:>14.1f}")
    print(f"{'P(kidney toxicity)':<30} {s.p_kidney_toxicity:>12.1%} {i.p_kidney_toxicity:>14.1%}")
    print(f"{'P(under-treatment)':<30} {s.p_under_treatment:>12.1%} {i.p_under_treatment:>14.1%}")
    print(f"{'P(optimal outcome)':<30} {s.p_optimal:>12.1%} {i.p_optimal:>14.1%}")
    print("=" * 66)
    reduction = s.p_kidney_toxicity / max(i.p_kidney_toxicity, 1e-6)
    print(f"Kidney toxicity risk reduction: {reduction:.1f}x")


if __name__ == "__main__":
    print_comparison(compare_dosing_strategies(n=8_000, seed=42))
