# Monte Carlo Dosimetry for Targeted Radionuclide Therapy

Monte Carlo simulation framework for Lu-177 DOTATATE dosimetry, implementing
variance reduction techniques, Bayesian biokinetic parameter estimation via MCMC,
population-level safety analysis, a REST API, and a full pytest test suite.

**Short version:** standard fixed dosing puts 65.6% of simulated patients above the
kidney safety limit. MC-informed individualized dosing brings that down to 4.2%.
These are model results, not clinical findings; see [Limitations](#limitations).

---

## Background

Lu-177 DOTATATE (Lutathera, FDA-approved 2018) is a targeted radionuclide therapy
for neuroendocrine tumors. A radioactive lutetium atom is attached to a molecule
that binds selectively to tumor cells, delivering radiation from the inside. The
kidneys are the dose-limiting organ. Too much radiation there causes permanent damage.

The problem: the standard fixed dose of 7.4 GBq ignores ~30% inter-patient
variability in biokinetic clearance, causing absorbed kidney dose to vary
dramatically between patients. This project models that variability and quantifies
the clinical impact.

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
│   ├── test_simulation.py          # 41 tests — physics model
│   ├── test_variance_reduction.py  # 34 tests — VR estimators
│   ├── test_mcmc.py                # 29 tests — MCMC sampler
│   ├── test_population_analysis.py # 28 tests — population sim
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

# Run the test suite (146 tests)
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
| GET | `/organs` | Reference doses and organ parameters |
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

where `S` is the organ-specific dose coefficient (Gy per MBq·h) from ICRP Publication 53,
and `cumulated_activity = A_fast/lambda_fast + A_slow/lambda_slow`.

### Variance Reduction

| Method | VRF (n=500) | Key idea |
|---|---|---|
| Naive MC | 1.0x | Baseline |
| Antithetic Variates | ~10x | Pair each draw z with -z |
| Control Variates | ~4.7x | Slow-component amplitude as correlated control |
| Importance Sampling | ~5.5x | Oversample high-dose tail |
| Quasi-MC (Halton) | ~54x | Scrambled low-discrepancy sequence |

### MCMC

Metropolis-Hastings with symmetric Gaussian random-walk proposal, inferring
slow-component parameters (A_slow, lambda_slow) from 4 simulated SPECT timepoints.
Acceptance rate ~47%, burn-in 3,000 / 20,000 iterations.

### Population Analysis

8,000 simulated patients with log-normal biokinetic variability (CV = 30%).
Three outcome categories: optimal (kidney safe + tumor effective), kidney
toxicity risk, and under-treatment.

The simulation is vectorized with NumPy and runs in a single process by default.
Passing `n_workers > 1` splits the cohort into separately seeded chunks run with
`multiprocessing.Pool`. Results are reproducible for a fixed seed and `n_workers`.

---

## Key Results

| Metric | Standard 7.4 GBq | Individualized MC |
|---|---|---|
| P(kidney toxicity) | 65.6% | 4.2% |
| P(under-treatment) | 0.6% | 13.9% |
| P(optimal outcome) | 33.8% | 81.9% |
| Mean kidney dose | 27.8 Gy | 20.3 Gy |

From 8,000 simulated patients (seed 42).

---

## Limitations

- **Doses per cycle are higher than published values.** The model's kidney dose for
  one 7.4 GBq cycle (about 26 Gy at population-mean parameters) is well above what
  clinical dosimetry studies report. The toxicity rates above follow from that, so
  read them as a comparison between strategies within this model, not as patient risk.
- **Some clearance rates need checking.** Lu-177 decays with a half-life of about
  6.65 days, or 0.0043 per hour, and activity cannot leave an organ more slowly than
  that. The slow-component rates for tumor, liver, spleen, and red marrow are below
  this value, which overstates their doses. Sampled kidney rates can fall below it too.
- **Personalized dosing assumes perfect knowledge.** The individualized strategy uses
  each simulated patient's exact kidney parameters. Real estimates come from noisy
  scans, so the real benefit would be smaller.

---

## Testing

```bash
# Run full suite with coverage report
pytest --cov=src --cov-report=term-missing

# Run specific module
pytest tests/test_simulation.py -v

# Skip slow tests
pytest -m "not slow"
```

146 tests across 5 modules covering physics functions, all 4 variance reduction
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

- Sandstrom et al. (2013). Individualized dosimetry of kidney and bone marrow. *J Nucl Med*, 54(1), 33-41.
- Ljungberg et al. (2016). MIRD Pamphlet No. 26. *J Nucl Med*, 57(1), 151-162.
- Dawson et al. (2010). Radiation-associated kidney injury. *Int J Radiat Oncol Biol Phys*, 76(3S), S108-S115.
- ICRP Publication 53 (1987). S-values for Lu-177.
- Niederreiter (1992). *Random Number Generation and Quasi-Monte Carlo Methods*. SIAM.
- Robert & Casella (2004). *Monte Carlo Statistical Methods* (2nd ed.). Springer.

---

## Author

Lexi Sierfeld, December 2025
