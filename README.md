# Monte Carlo Dosimetry for Targeted Radionuclide Therapy

Monte Carlo simulation framework for Lu-177 DOTATATE dosimetry, implementing
variance reduction techniques, Bayesian biokinetic parameter estimation via MCMC,
population-level safety analysis, a REST API, and a full pytest test suite.

**Short version:** the standard fixed course delivers a mean kidney dose that is
safely under the tolerance limit, yet 26% of simulated patients still exceed it,
because the spread between patients is wide. Dosimetry-guided individualized
dosing cuts that to 7% and raises the share of patients who get both a safe
kidney dose and a tumoricidal one from 57% to 70%.

The biokinetic model is calibrated to published dosimetry: its simulated
population mean reproduces the NETTER-1 absorbed doses for kidneys, liver,
spleen and red marrow to within 1%. These are still model results, not clinical
findings; see [Limitations](#limitations).

---

## Background

Lu-177 DOTATATE (Lutathera, FDA-approved 2018) is a targeted radionuclide therapy
for neuroendocrine tumors. A radioactive lutetium atom is attached to a molecule
that binds selectively to tumor cells, delivering radiation from the inside. The
kidneys are the dose-limiting organ. Too much radiation there causes permanent damage.

Treatment is a course of 4 cycles of 7.4 GBq, 29.6 GBq in total, and the 23 Gy
kidney tolerance applies to the dose accumulated over that whole course. The
problem: a fixed course ignores the inter-patient variability in biokinetic
clearance, which is wide enough (CV ~45% in the NETTER-1 dosimetry) that the same
administered activity produces kidney doses ranging from under 10 Gy to over
40 Gy. This project models that variability and quantifies the clinical impact.

---

## Project Structure

```
lu177-dosimetry/
│
├── README.md
├── requirements.txt       # runtime dependencies (what the image installs)
├── requirements-dev.txt   # pytest + Jupyter
├── Dockerfile
├── pytest.ini
│
├── src/
│   ├── simulation.py          # biokinetic model + naive MC estimator
│   ├── variance_reduction.py  # antithetic, control variates, IS, QMC
│   ├── mcmc.py                # Metropolis-Hastings MCMC + posterior analysis
│   ├── population_analysis.py # population-level safety simulation
│   └── visualization.py       # all plotting functions
│
├── api/
│   └── app.py                 # FastAPI REST service (6 endpoints)
│
├── tests/
│   ├── conftest.py
│   ├── test_simulation.py          # 57 tests — physics model
│   ├── test_variance_reduction.py  # 29 tests — VR estimators
│   ├── test_mcmc.py                # 30 tests — MCMC sampler
│   ├── test_population_analysis.py # 29 tests — population sim
│   └── test_api.py                 # 18 tests — REST endpoints
│
├── benchmarks/
│   └── benchmark_performance.py   # run time, VRF, ESS/s, throughput
│
├── figures/                   # generated figures (PNG)
│   ├── part1_baseline.png
│   ├── part2_variance_reduction.png
│   ├── part3_mcmc.png
│   └── part4_population.png
│
├── paper/
│   └── writeup.docx            # full project writeup
│
└── examples/
    └── quickstart.ipynb       # end-to-end walkthrough notebook
```

---

## Quickstart

```bash
# Install dependencies (requirements-dev.txt adds pytest and Jupyter)
pip install -r requirements.txt -r requirements-dev.txt

# Run the test suite (163 tests)
pytest

# Run each module standalone (prints key results)
cd src
python simulation.py
python variance_reduction.py
python mcmc.py
python population_analysis.py
cd ..

# Start the REST API (http://localhost:8000/docs for Swagger UI)
uvicorn api.app:app --reload --port 8000

# Run performance benchmarks
python benchmarks/benchmark_performance.py
```

Or open `examples/quickstart.ipynb` for an end-to-end walkthrough.

---

## Docker

```bash
# Build
docker build -t mc-dosimetry .

# Run (exposes API at localhost:8000)
docker run -p 8000:8000 mc-dosimetry

# Swagger UI available at http://localhost:8000/docs
```

The image installs `requirements.txt` only, so it carries the API and the
simulation code without pytest or Jupyter.

---

## REST API

The FastAPI service exposes six endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness probe |
| GET | `/organs` | Reference course doses and organ parameters |
| POST | `/dose/estimate` | MIRD dose for a single patient |
| POST | `/simulate/population` | Population outcome comparison |
| POST | `/simulate/mcmc` | Bayesian MCMC for one patient |
| POST | `/simulate/variance` | Benchmark variance reduction methods |

Interactive docs: `http://localhost:8000/docs`

> **CORS**: The API is configured with `allow_origins=["*"]` — intentionally permissive for local development and demo use. Restrict to specific origins before any production deployment.

---

## Methods

### Physical Model

Organ time-activity curves follow a bi-exponential model:

```
A(t) = A_fast * exp(-lambda_fast * t) + A_slow * exp(-lambda_slow * t)
```

Absorbed dose is computed via the MIRD formula:

```
D = S * cumulated_activity * administered_activity
```

where `S` is the organ-specific dose coefficient (Gy per MBq·h) and
`cumulated_activity = A_fast/lambda_fast + A_slow/lambda_slow`. Doses are
reported for the full 29.6 GBq course unless stated otherwise.

### Calibration

Every parameter that sets a dose level is tied to a published source:

| Quantity | Value | Source |
|---|---|---|
| S-values (self-dose) | kidneys 0.204, liver 0.0376, spleen 0.377, red marrow 0.0349 mGy/(MBq·h) | IDAC-Dose 2.1 adult male, tabulated by the EANM (Sjögreen Gleisner et al. 2022) |
| Tumor S-value | local energy deposition, 0.0853 mJ/(MBq·h) per g over a 20 g lesion | EANM (2022) |
| Slow-component effective half-lives | kidneys 51 h, liver 67 h, spleen 68 h, tumor 77 h | Hänscheid et al. (2018), medians |
| Uptake amplitudes | fitted so the simulated mean matches the published mean | FDA label Table 3 / Bodei et al. (2025) |
| Inter-patient CV | 0.40, giving a kidney dose CV of 0.44 | label SD/mean = 0.45 |
| Kidney tolerance | 23 Gy, cumulative over the course | Garske-Román et al. (2018) |
| Tumor control dose | 95 Gy, cumulative | Hebert et al. (2024) |
| Dosimetry uncertainty | 10% (1 sigma) on the imaging-based estimate | Hänscheid et al. (2018) |

Three choices in the model are *not* taken from a source, and are assumptions:
the 4-hour fast-phase half-life (1.5 h for red marrow), the split of uptake
between the fast and slow components, and the factors that scale inter-patient
spread across parameters (0.5 on the clearance rates, 0.8 on the fast
amplitude). None of them changes the mean dose, which the amplitudes are fitted
to, but the last one does affect the width of the dose distribution and so the
exceedance rates. See Limitations.

**Mean or median?** The uptake amplitudes are set to match these published
figures, so the agreement below is a calibration check, not independent
validation. What it does check is that the right quantity is matched. Dose is a
convex function of the sampled parameters, so the average dose across patients
is about 10% higher than the dose of a patient with average parameters. The
NETTER-1 figures are averages over patients, so they are matched against the
simulated mean (`expected_dose()`). The lesion figure is a median, which is
approximately preserved under the map from parameters to dose, so it is matched
against the simulated median instead. The preservation is only approximate
because each dose combines several random parameters rather than transforming a
single one.

| Organ | Model (population mean) | Published |
|---|---|---|
| Kidneys | 19.4 Gy | 19.4 ± 8.7 Gy |
| Spleen | 25.2 Gy | 25.1 ± 23.8 Gy |
| Liver | 8.9 Gy | 8.9 ± 6.7 Gy |
| Red marrow | 1.0 Gy | 1.0 ± 0.8 Gy |
| Tumor, per cycle (median) | 32.2 Gy | 32 Gy median (Hebert et al. 2024) |

An earlier version of this model matched the label against the dose at mean
parameters, which inflated simulated population dose by about 10% and the
toxicity rate from 26% to 34%. Tests now assert each figure against the right
statistic, and another asserts that no organ clears more slowly than Lu-177
itself decays, which is physically impossible.

### Variance Reduction

| Method | VRF (n=500) | Key idea |
|---|---|---|
| Naive MC | 1.0x | Baseline |
| Antithetic Variates | ~5.3x | Pair each draw z with -z |
| Control Variates | ~4.7x | Slow-component amplitude as correlated control |
| Importance Sampling | ~6.4x | Oversample high-dose tail |
| Quasi-MC (Halton) | ~48x | Scrambled low-discrepancy sequence |

Measured over 6,000 trials. All four estimate the exact population mean
(19.41 Gy) to within 0.01 Gy.

### MCMC

Metropolis-Hastings with symmetric Gaussian random-walk proposal, inferring
slow-component parameters (A_slow, lambda_slow) from 4 simulated SPECT timepoints.
Acceptance rate ~30%, effective sample size ~770, burn-in 3,000 / 20,000 iterations.

The demo patient is deliberately borderline: a true course dose of 23.8 Gy
against a 23 Gy limit. A point estimate would simply report a number near the
limit; the posterior reports a 76% probability of exceeding it, which is the
quantity a treatment decision actually needs.

### Population Analysis

Simulated patients with log-normal biokinetic variability. Three outcome
categories, judged on the dose accumulated over the whole course: optimal
(kidney safe + tumor dose above the control threshold), kidney toxicity risk,
and under-treatment.

The individualized strategy prescribes the course activity that puts each
patient at 20 Gy, 3 Gy below the limit, clipped to 1-9 cycles. It works from the
kidney dose rate as *estimated from imaging*, with 10% error, so it is informed
rather than clairvoyant: that is why its residual toxicity rate is 7% and not 0%.

The simulation is vectorized with NumPy and runs in a single process by default.
Passing `n_workers > 1` splits the cohort into separately seeded chunks run with
`multiprocessing.Pool`. Results are reproducible for a fixed seed and `n_workers`.

---

## Key Results

| Metric | Fixed 29.6 GBq course | Dosimetry-guided |
|---|---|---|
| P(kidney toxicity) | 26.4% | 7.4% |
| P(under-treatment) | 17.0% | 22.4% |
| P(optimal outcome) | 56.6% | 70.2% |
| Mean kidney dose | 19.4 Gy | 20.0 Gy |
| Mean course activity | 29.6 GBq | 35.7 GBq |

From 200,000 simulated patients (seed 42). The figures come from a separate
8,000-patient run, so they read 27.2% and 7.2% rather than 26.4% and 7.4%.

Two things are worth saying out loud when reading this table. First, the mean
kidney dose under fixed dosing (19.4 Gy) is well *below* the 23 Gy limit, and a
quarter of patients still exceed it: the problem is the spread, not the average,
which is exactly the case for simulating the distribution rather than computing
one number. Second, individualized dosing increases under-treatment from 17% to
22%. It raises activity for patients whose kidneys clear quickly, but it also
*lowers* it for patients whose kidneys retain the drug, and some of those
patients have tumors that then miss the control threshold. That trade-off is
real, not an artifact.

### An outside check

The 26% figure can be compared against a study the model was never fitted to.
Garske-Román et al. (2018) treated 200 patients with 7.4 GBq cycles and kept
going until the measured kidney dose reached 23 Gy. Their Table 6 covers the
181 patients in the largest tumour groups; 35 of them, or 19%, had reached
23 Gy by the end of a fourth cycle. The model puts 26% of patients over the
same limit after the same four cycles.

Nothing in the calibration used that number: the amplitudes were fitted to
NETTER-1 mean doses, and the 23 Gy limit is a threshold, not a fitted
parameter. The remaining gap also has a known direction. Patients in that series
who stopped early for progression or marrow toxicity never accumulated the dose
they would otherwise have reached, so 19% is likely a floor rather than a
matched estimate.

---

## Limitations

- **Simulated patients, not real ones.** Biokinetics are drawn from
  log-normal distributions calibrated to published summary statistics, not from
  individual patient data. Tumor and kidney parameters are drawn independently,
  though in real patients a high tumor burden affects renal clearance.
- **Tumor dose is modeled as constant across cycles.** Published series show the
  lesion dose falling 6-14% per cycle as tumors shrink and receptor density drops
  (Roth et al. 2022), which the model does not capture. Holding the first-cycle
  median of 32 Gy across all four cycles gives a cumulative 128 Gy, which sits
  between the two published medians: 94.4 Gy in Hebert et al. (2024) and 134 Gy
  in the NETTER-1 dosimetry substudy (Bodei et al. 2025). It is defensible, but
  it is an assumption, and relative to Hebert it understates under-treatment.
- **The 95 Gy tumor control threshold is a single-study value** (Hebert et al.
  2024, 35 patients) and other series put the dose-response elsewhere. The
  under-treatment rates move with it; the kidney results do not.
- **Toxicity means exceeding a dose limit, not observed harm.** Patients above
  23 Gy are counted as at risk. In the 200-patient series that used this limit,
  4% developed grade 2 or higher kidney toxicity, so dose exceedance overstates
  actual injury.
- **Fixed 10% dosimetry uncertainty.** Real estimation error varies with imaging
  protocol and patient, and is correlated across a patient's cycles.
- **Three parameters are assumptions, not published values.** The 4-hour
  fast-phase half-life, the fast/slow uptake split, and the 0.5 and 0.8 factors
  on inter-patient spread were chosen, not sourced. The first two are absorbed
  by the amplitude fit and barely move the dose. The spread factors do matter:
  they set how wide the dose distribution is, and the exceedance rates are a
  property of that width.

---

## Testing

```bash
# Run full suite with coverage report
pytest --cov=src --cov-report=term-missing

# Run specific module
pytest tests/test_simulation.py -v
```

163 tests across 5 modules covering physics functions, all 4 variance reduction
estimators, MCMC sampler diagnostics, population simulation correctness, and all
REST API endpoints.

---

## Connections to ML

The techniques here are closely related to methods used throughout modern ML:

- **Control variates** = REINFORCE baseline in policy gradient RL
- **Importance sampling** = importance-weighted autoencoders (IWAE), which
  reweight posterior samples by a likelihood ratio; a plain VAE does not
- **Metropolis-Hastings** = ancestor of HMC (used in Stan, NumPyro)
- **Quasi-MC** = used in hyperparameter search, GP approximations

---

## References

- FDA prescribing information for lutetium Lu 177 dotatate, Table 3 (NETTER-1 dosimetry, n=20).
- Bodei et al. (2025). Dosimetry of [177Lu]Lu-DOTATATE in patients with advanced midgut neuroendocrine tumors: results from a substudy of the phase III NETTER-1 trial. *J Nucl Med*, 66(3), 449-456.
- Sjögreen Gleisner et al. (2022). EANM dosimetry committee recommendations for dosimetry of 177Lu-labelled somatostatin-receptor- and PSMA-targeting ligands. *Eur J Nucl Med Mol Imaging*, 49(6), 1778-1809.
- Hänscheid et al. (2018). Dose mapping after endoradiotherapy with 177Lu-DOTATATE/DOTATOC by a single measurement after 4 days. *J Nucl Med*, 59(1), 75-81.
- Garske-Román et al. (2018). Prospective observational study of 177Lu-DOTA-octreotate therapy in 200 patients. *Eur J Nucl Med Mol Imaging*, 45(6), 970-988.
- Hebert et al. (2024). Absorbed dose-response relationship in patients with gastroenteropancreatic neuroendocrine tumors treated with [177Lu]Lu-DOTATATE. *J Nucl Med*, 65(6), 923-930.
- Roth et al. (2022). Dosimetric quantities in neuroendocrine tumors over treatment cycles with 177Lu-DOTATATE. *J Nucl Med*, 63(3), 399-405.
- Sandstrom et al. (2013). Individualized dosimetry of kidney and bone marrow. *J Nucl Med*, 54(1), 33-41.
- Ljungberg et al. (2016). MIRD Pamphlet No. 26. *J Nucl Med*, 57(1), 151-162.
- Dawson et al. (2010). Radiation-associated kidney injury. *Int J Radiat Oncol Biol Phys*, 76(3 Suppl), S108-S115.
- Burda, Grosse & Salakhutdinov (2015). Importance weighted autoencoders. arXiv:1509.00519.
- Niederreiter (1992). *Random Number Generation and Quasi-Monte Carlo Methods*. SIAM.
- Robert & Casella (2004). *Monte Carlo Statistical Methods* (2nd ed.). Springer.

---

## Author

Lexi Sierfeld, December 2025 (recalibrated December 2026)
