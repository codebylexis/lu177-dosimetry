# Monte Carlo Dosimetry for Targeted Radionuclide Therapy

Monte Carlo simulation framework for Lu-177 DOTATATE dosimetry, implementing
variance reduction techniques, Bayesian biokinetic parameter estimation via MCMC,
population-level safety analysis, a REST API, and a full pytest test suite.

**Short version:** the standard fixed course delivers a mean kidney dose that is
safely under the tolerance limit, yet 34% of simulated patients still exceed it,
because the spread between patients is wide. Dosimetry-guided individualized
dosing cuts that to 8% and raises the share of patients who get both a safe
kidney dose and a tumoricidal one from 51% to 65%.

The biokinetic model is calibrated to published dosimetry: at population-mean
parameters it reproduces the NETTER-1 absorbed doses in the FDA label to within
2% for kidneys, liver, spleen and red marrow. These are still model results, not
clinical findings; see [Limitations](#limitations).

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
├── requirements.txt
├── Dockerfile
├── pytest.ini
│
├── src/
│   ├── simulation.py          # biokinetic model + naive MC estimator
│   ├── variance_reduction.py  # antithetic, control variates, IS, QMC
│   ├── mcmc.py                # Metropolis-Hastings MCMC + posterior analysis
│   ├── population_analysis.py # 8,000-patient safety simulation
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
│   └── test_api.py                 # 14 tests — REST endpoints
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
# Install dependencies
pip install -r requirements.txt

# Run the test suite (159 tests)
pytest

# Run each module standalone (prints key results)
cd src
python simulation.py
python variance_reduction.py
python mcmc.py
python population_analysis.py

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

Every parameter is tied to a published source rather than fitted:

| Quantity | Value | Source |
|---|---|---|
| S-values (self-dose) | kidneys 0.204, liver 0.0376, spleen 0.377, red marrow 0.0349 mGy/(MBq·h) | IDAC-Dose 2.1 adult male, tabulated by the EANM (Sjögreen Gleisner et al. 2022) |
| Tumor S-value | local energy deposition, 0.0853 mJ/(MBq·h) per g over a 20 g lesion | EANM (2022) |
| Slow-component effective half-lives | kidneys 51 h, liver 67 h, spleen 68 h, tumor 77 h | Hänscheid et al. (2018), medians |
| Uptake amplitudes | set so course doses match the label | FDA label Table 3 (NETTER-1) |
| Inter-patient CV | 0.40, giving a kidney dose CV of 0.44 | label SD/mean = 0.45 |
| Kidney tolerance | 23 Gy, cumulative over the course | Garske-Román et al. (2018) |
| Tumor control dose | 95 Gy, cumulative | Santoro et al. (2024) |
| Dosimetry uncertainty | 10% (1 sigma) on the imaging-based estimate | Hänscheid et al. (2018) |

Validation against the label (dose per 29.6 GBq course):

| Organ | Model | FDA label (NETTER-1) |
|---|---|---|
| Kidneys | 19.4 Gy | 19.4 ± 8.7 Gy |
| Spleen | 25.0 Gy | 25.1 ± 23.8 Gy |
| Liver | 8.8 Gy | 8.9 ± 6.7 Gy |
| Red marrow | 1.0 Gy | 1.0 ± 0.8 Gy |
| Tumor (per cycle) | 32.1 Gy | 32.0 Gy median (Santoro et al. 2024) |

A test asserts each of these, and another asserts that no organ clears more
slowly than Lu-177 itself decays, which is physically impossible.

### Variance Reduction

| Method | VRF (n=500) | Key idea |
|---|---|---|
| Naive MC | 1.0x | Baseline |
| Antithetic Variates | ~5.3x | Pair each draw z with -z |
| Control Variates | ~4.7x | Slow-component amplitude as correlated control |
| Importance Sampling | ~6.4x | Oversample high-dose tail |
| Quasi-MC (Halton) | ~48x | Scrambled low-discrepancy sequence |

Measured over 6,000 trials. All four estimate the exact population mean
(21.32 Gy) to within 0.01 Gy.

### MCMC

Metropolis-Hastings with symmetric Gaussian random-walk proposal, inferring
slow-component parameters (A_slow, lambda_slow) from 4 simulated SPECT timepoints.
Acceptance rate ~30%, effective sample size ~830, burn-in 3,000 / 20,000 iterations.

The demo patient is deliberately borderline: a true course dose of 23.8 Gy
against a 23 Gy limit. A point estimate would simply report a number near the
limit; the posterior reports a 77% probability of exceeding it, which is the
quantity a treatment decision actually needs.

### Population Analysis

8,000 simulated patients with log-normal biokinetic variability. Three outcome
categories, judged on the dose accumulated over the whole course: optimal
(kidney safe + tumor dose above the control threshold), kidney toxicity risk,
and under-treatment.

The individualized strategy prescribes the course activity that puts each
patient at 20 Gy, 3 Gy below the limit, clipped to 1-9 cycles. It works from the
kidney dose rate as *estimated from imaging*, with 10% error, so it is informed
rather than clairvoyant: that is why its residual toxicity rate is 8% and not 0%.

The simulation is vectorized with NumPy and runs in a single process by default.
Passing `n_workers > 1` splits the cohort into separately seeded chunks run with
`multiprocessing.Pool`. Results are reproducible for a fixed seed and `n_workers`.

---

## Key Results

| Metric | Fixed 29.6 GBq course | Dosimetry-guided |
|---|---|---|
| P(kidney toxicity) | 34.3% | 7.7% |
| P(under-treatment) | 15.1% | 27.3% |
| P(optimal outcome) | 50.6% | 65.0% |
| Mean kidney dose | 21.3 Gy | 20.0 Gy |
| Mean course activity | 29.6 GBq | 32.7 GBq |

From 200,000 simulated patients (seed 42); the figures use 8,000.

Two things are worth saying out loud when reading this table. First, the mean
kidney dose under fixed dosing (21.3 Gy) is *below* the 23 Gy limit: the problem
is the spread, not the average, which is exactly the case for simulating the
distribution rather than computing one number. Second, individualized dosing
increases under-treatment from 15% to 27%. It raises activity for patients whose
kidneys clear quickly, but it also *lowers* it for patients whose kidneys retain
the drug, and some of those patients have tumors that then miss the control
threshold. That trade-off is real, not an artifact.

---

## Limitations

- **One average patient, not a cohort of real ones.** Biokinetics are drawn from
  log-normal distributions calibrated to published summary statistics, not from
  individual patient data. Tumor and kidney parameters are drawn independently,
  though in real patients a high tumor burden affects renal clearance.
- **Tumor dose is modeled as constant across cycles.** Published series show the
  lesion dose falling 6-14% per cycle as tumors shrink and receptor density drops
  (Gustafsson et al. 2022), which the model does not capture. It therefore
  overstates the cumulative tumor dose somewhat, and so understates
  under-treatment.
- **The 95 Gy tumor control threshold is a single-study value** (Santoro et al.
  2024, 35 patients) and other series put the dose-response elsewhere. The
  under-treatment rates move with it; the kidney results do not.
- **Toxicity means exceeding a dose limit, not observed harm.** Patients above
  23 Gy are counted as at risk. In the 200-patient series that used this limit,
  4% developed grade 2 or higher kidney toxicity, so dose exceedance overstates
  actual injury.
- **Fixed 10% dosimetry uncertainty.** Real estimation error varies with imaging
  protocol and patient, and is correlated across a patient's cycles.

---

## Testing

```bash
# Run full suite with coverage report
pytest --cov=src --cov-report=term-missing

# Run specific module
pytest tests/test_simulation.py -v
```

159 tests across 5 modules covering physics functions, all 4 variance reduction
estimators, MCMC sampler diagnostics, population simulation correctness, and all
REST API endpoints.

---

## Connections to ML

The techniques here are closely related to methods used throughout modern ML:

- **Control variates** = REINFORCE baseline in policy gradient RL
- **Importance sampling** = ELBO estimation in variational autoencoders
- **Antithetic variates** = related to the reparameterization trick in VAEs
- **Metropolis-Hastings** = ancestor of HMC (used in Stan, NumPyro)
- **Quasi-MC** = used in neural architecture search, GP approximations

---

## References

- FDA prescribing information for lutetium Lu 177 dotatate, Table 3 (NETTER-1 dosimetry, n=20).
- Sjögreen Gleisner et al. (2022). EANM dosimetry committee guidance: molecular radiotherapy with Lu-177. *Eur J Nucl Med Mol Imaging*, 49, 1778-1809.
- Hänscheid et al. (2018). Dose mapping after endoradiotherapy by a single measurement after 4 days. *J Nucl Med*, 59(1), 75-81.
- Garske-Román et al. (2018). Prospective observational study of Lu-177-DOTA-octreotate in 200 patients. *Eur J Nucl Med Mol Imaging*, 45(6), 970-988.
- Santoro et al. (2024). Absorbed dose-response relationship in GEP-NETs treated with Lu-177-DOTATATE. *J Nucl Med*, 65(7), 1000-1006.
- Gustafsson et al. (2022). Tumor-absorbed dose over cycles in Lu-177-DOTATATE. *J Nucl Med*, 63(7), 1058-1065.
- Sandstrom et al. (2013). Individualized dosimetry of kidney and bone marrow. *J Nucl Med*, 54(1), 33-41.
- Ljungberg et al. (2016). MIRD Pamphlet No. 26. *J Nucl Med*, 57(1), 151-162.
- Dawson et al. (2010). Radiation-associated kidney injury. *Int J Radiat Oncol Biol Phys*, 76(3S), S108-S115.
- Niederreiter (1992). *Random Number Generation and Quasi-Monte Carlo Methods*. SIAM.
- Robert & Casella (2004). *Monte Carlo Statistical Methods* (2nd ed.). Springer.

---

## Author

Lexi Sierfeld, December 2025 (recalibrated December 2026)
