# Airfoil surrogate models

Machine-learning surrogates for 2D airfoil CFD. Given an airfoil shape, angle of attack and Reynolds number, the models predict **lift (Cl)**, **drag (Cd)** and the **surface pressure distribution (Cp)** in microseconds instead of the minutes-to-hours a RANS simulation takes.

**Full write-up with results: [REPORT.md](REPORT.md).**

The project compares simple classical models with neural networks. It tests every model on more than accuracy:

- **Interpolation:** does it work on new airfoils inside the training range?
- **Data scarcity:** does it still work with only 200 training simulations?
- **Extrapolation:** does it hold up at Reynolds numbers and angles outside the training range?
- **Physics consistency:** does the predicted pressure integrate back to the right lift?

## Data

[AirfRANS](https://github.com/Extrality/AirfRANS) (Bonnet et al., NeurIPS 2022 Datasets and Benchmarks):

- 1000 steady, incompressible 2D RANS simulations with the k-ω SST turbulence model.
- Airfoils: NACA 4- and 5-digit.
- Reynolds number: 2–6 million.
- Angle of attack: −5° to 15°.

The four official splits are used unchanged:

| Task | Train | Test | What it tests |
|---|---|---|---|
| `full` | 800 | 200 | new airfoils, same flow range |
| `scarce` | 200 | 200 (full test) | the same with 4× less data |
| `reynolds` | 504 (Re 3–5 M) | 496 (Re outside 3–5 M) | Reynolds extrapolation, both sides |
| `aoa` | 804 (α −2.5° to 12.5°) | 196 (α outside) | angle extrapolation, both sides |

Model selection uses 10% of each training set (seed 0). Two kinds of validation set are compared:

- **random:** a random 10% of the training set.
- **edge:** the most extreme Re or α cases, half from the low end and half from the high end. This imitates the extrapolation that the test set asks for.

After selection, each model is retrained on train + validation and scored once on the test set.

## Inputs and targets

- **Inputs:** five numbers per case: thickness, maximum camber, camber position, α (degrees) and Re. They are computed from the NACA designation. 4-digit airfoils with position digit P = 0 are treated as symmetric, whatever the camber digit says.
- **Lift:** Cl, scored by mean absolute error. Relative error is useless near Cl = 0.
- **Drag:** Cd, fitted as log Cd and scored by mean relative error.
- **Surface pressure:** Cp, resampled to 128 cosine-spaced points per surface (256 outputs). Resampling alone changes the integrated lift by less than 2.5 × 10⁻⁴.

## Models

| Model | Notes |
|---|---|
| Polynomial ridge regression | degree 1–4 with ridge penalty |
| Gaussian process (GP) | RBF or Matérn-5/2 kernel |
| GP, capped | signal variance capped at 1, 10 or 100 (picked on validation) |
| GP + linear | linear trend plus GP on the residual |
| Gradient-boosted trees | scikit-learn `HistGradientBoostingRegressor` |
| MLP | PyTorch, SiLU, AdamW, cosine learning-rate decay, fixed epoch budget; one network per target |
| Cp MLP | one network predicting all 256 surface Cp values at once (MSE on raw Cp) |

Hyperparameters for every model are chosen by grid search on the validation set (see `configs/`).

## Results

### Surface pressure, Cp

One MLP predicts all 256 surface points at once. The physics check integrates the predicted Cp around the airfoil to get pressure lift, and compares it with the same integral of the true Cp.

| Task / validation | Cp MAE | Cp 95th pct (per point) | Worst point per airfoil, median | Lift from integrated Cp, MAE |
|---|---|---|---|---|
| full | **0.014** | 0.047 | 0.03 | **0.016** |
| scarce | 0.025 | 0.072 | 0.09 | 0.022 |
| reynolds / random | 0.027 | 0.084 | 0.10 | 0.029 |
| reynolds / edge | 0.025 | 0.066 | 0.09 | 0.021 |
| aoa / random | 0.029 | 0.084 | 0.13 | 0.020 |
| aoa / edge | 0.026 | 0.070 | 0.15 | 0.018 |

- Most of the error sits at the **leading-edge suction peak.** On the `full` test set, 77% of airfoils have their worst point within the first 2% of chord. The mean error there is 0.050, against 0.010 on the rest of the surface. The worst cases are at high α, where the peak is sharpest.
- **Lift from the integrated Cp is close to the direct lift models:** 0.016 versus 0.012 (GP) and 0.013 (MLP) on `full`. So the predicted pressure is physically consistent, at a small cost in lift accuracy.
- Prediction takes about 2 µs per airfoil for the full distribution.
- The single worst test case is a strongly cambered airfoil (6.1% camber) at α = −3°. There the model overpredicts the suction peak on the lower surface by about 2.5 in Cp: few training cases have a sharp lower-surface peak.

![Cp predictions](figures/cp/cp_predictions.png)
![Cp error along the chord and integrated lift](figures/cp/cp_error.png)

![Test error by task](figures/baselines/errors_by_task.png)
![Angle extrapolation](figures/baselines/aoa_extrapolation.png)

## Cost

One AirfRANS simulation takes about **25 min on 16 CPU cores** (AirfRANS paper, Table 4; meshes of 250,000–300,000 cells). The surrogates were timed on a single CPU core, trained on the full training set (800 cases):

| Model | Training | Prediction per case (batch) |
|---|---|---|
| Polynomial ridge | < 0.01 s | 2 µs |
| GP (all variants) | 3–4 s | 7–9 µs |
| Boosted trees | 0.2–0.8 s | 30–150 µs |
| MLP, one network | 4–10 s | 1 µs |
| MLP ensemble (5) | 20–50 s | 6 µs |
| Cp network (256 points) | 17 s | 3 µs |

Training and prediction are negligible next to CFD, so the only real cost is the training data: 800 runs (about 330 h on the 16-core machine). The surrogate pays off once it replaces more CFD runs than it took to build: after 800 designs, or 200 designs with the scarce training set.

![Cost](figures/cost/cost.png)

## Limitations

- Results hold only for NACA 4- and 5-digit airfoils, k-ω SST RANS, incompressible flow, Re 2–6 M and α −5° to 15°.
- No stall in the data, but 169 of 1000 cases have separated flow (backward wall friction): trailing-edge separation at high α, and lower-surface separation on thin cambered airfoils at negative α. All models fail 2–5× more often on these cases.
- The models take NACA parameters as inputs, so they cannot handle arbitrary shapes yet.
- Uncertainty intervals assume normally distributed errors. Real errors have heavy tails, and rare separated-flow cases (thin cambered airfoils at negative α) are missed confidently by every model.

## Reproduce

Requires Python 3.14 and about 25 GB of disk space for the downloaded dataset.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download AirfRANS (pre-processed version, no OpenFOAM files) into `data/AirfRANS`:

```python
import airfrans as af
af.dataset.download(root="data/AirfRANS", file_name="Dataset", unzip=True, OpenFOAM=False)
```

Then run the pipeline:

```bash
python src/extract.py --root data/AirfRANS/Dataset --out data/processed   # scalars.csv + surface.npz
python src/explore.py                                                     # figures/exploration
python src/train_baselines.py                                             # results/baselines
python src/train_mlp.py                                                   # results/mlp
python src/train_cp.py                                                    # results/cp
python src/plot_baselines.py                                              # figures/baselines
python src/plot_cp.py                                                     # figures/cp
python src/train_baselines.py --config configs/residual_baselines.yaml --out results/residual_baselines
python src/train_mlp.py --config configs/residual_mlp.yaml --out results/residual_mlp
python src/compare_residual.py                                            # figures/residual
python src/uncertainty.py                                                 # results/uncertainty
python src/plot_uncertainty.py                                            # figures/uncertainty
python src/plot_mlp_vs_baselines.py                                       # figures/mlp_vs_baselines
python src/failure_modes.py                                               # results/failure_modes (reads raw data)
python src/plot_failure_modes.py                                          # figures/failure_modes
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python src/cost.py               # results/cost (single-core timings)
python src/plot_cost.py                                                   # figures/cost
pytest -q
```

Every training run is logged to a local MLflow store (`mlflow.db`, telemetry switched off). To browse the runs, start the UI and open http://127.0.0.1:5001:

```bash
MLFLOW_DISABLE_TELEMETRY=true mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

## Repository layout

```
configs/    hyperparameter grids and run settings (YAML)
src/
  extract.py          AirfRANS -> tabular scalars and ordered surface Cp
  data.py             loading, geometric features, splits, validation sets
  explore.py          exploration figures
  models.py           classical baselines
  mlp.py              PyTorch MLP regressor
  cp.py               Cp resampling, integration back to lift, Cp metrics
  train_*.py          grid search, retraining, test evaluation, MLflow logging
  evaluate.py         metrics
  plot_baselines.py   comparison figures
  plot_cp.py          Cp model figures
  physics.py          thin-airfoil and flat-plate formulas for residual models
  compare_residual.py direct vs residual comparison
  uncertainty.py      MLP ensembles vs GP uncertainty, calibration checks and recalibration
  plot_uncertainty.py calibration and error-vs-uncertainty figures
  plot_mlp_vs_baselines.py  MLP vs every baseline, per task
  separation.py       separated-flow detection from the wall shear stress
  failure_modes.py    error vs distance from the training data, failures, separation
  plot_failure_modes.py  extrapolation and separation figures
  cost.py             single-core training/prediction benchmark and break-even
  plot_cost.py        cost figure
  tracking.py         MLflow helpers
tests/      pytest suite
results/    summary.csv / selection.csv / predictions per model family
figures/    exploration and comparison figures
```

## Roadmap

- [x] Data extraction, exploration, classical baselines
- [x] MLP for Cl and Cd
- [x] Surface Cp model and physics check
- [x] Residual models on thin-airfoil theory and flat-plate friction
- [x] Ensembles and calibrated uncertainty
- [x] Extrapolation and failure-mode analysis
- [x] Cost accounting
- [x] Write-up ([REPORT.md](REPORT.md))

## Citation

If you use the data, cite AirfRANS:

> F. Bonnet, J. A. Mazari, P. Cinnella, P. Gallinari. *AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier–Stokes Solutions.* NeurIPS 2022 Datasets and Benchmarks Track.
