# Numerical study for the JSSC manuscript (Koopman–Zubov DOA estimation)

Requirements: Python >= 3.10 with numpy, scipy, matplotlib, and Jupyter.

## Notebooks (run these)
| Notebook | Content | Writes |
|---|---|---|
| `Ex1.ipynb` | planar system with closed-form Zubov function | `results/ex1_main.json`, `results/ex1_sweep.json` |
| `Ex2.ipynb` | reversed van der Pol oscillator | `results/ex2_*.json` |
| `Ex3.ipynb` | single-machine–infinite-bus power system | `results/ex3_*.json` |
| `Ex4.ipynb` | two-machine power system (4 states) | `results/ex4_*.json` |
| `Figures_and_Tables.ipynb` | paper figures and LaTeX table rows from `results/*.json` | `figures/*.pdf`, `figures/table_*.tex` |

Each example notebook: (1) defines the system and the cutoff, (2) lists the hyperparameters,
(3) walks through one seed (data, fit, threshold, metrics, plot), (4) runs the main study over 20 seeds,
(5) runs the sample-size sweep over 10 seeds. Every record is appended to the JSON file as soon as it is
computed; re-running a notebook skips records that already exist (delete the JSON file to recompute).

## Modules
- `zubov_kernel.py` – Algorithm 1 (kernel estimator), EDMD baseline, vectorized RK4, cost integrals, metrics
- `doa_study.py`    – experiment driver used by the notebooks (`run_study`, `summarize`)
- `examples.py`     – the four systems (used by `make_figures.py`; identical to the notebook definitions)
- `make_figures.py` – figure and table generation
- `tune.py`, `tune_edmd.py` – hyperparameter selection on a separate tuning dataset (seed 12345)

`archive/` holds earlier script-based runs (identical accuracies, different timings).
