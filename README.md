# Airfoil surrogate models

Machine-learning surrogates for 2D airfoil CFD. Given an airfoil shape, angle of attack and Reynolds number, the models predict **lift (Cl)**, **drag (Cd)** and the **surface pressure distribution (Cp)** in microseconds instead of the minutes-to-hours a RANS simulation takes.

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

### Lift, Cl: mean absolute error on test

| Task / validation | Poly ridge | GP | GP capped | GP + linear | Boosted trees | MLP |
|---|---|---|---|---|---|---|
| full | 0.0144 | **0.0116** | **0.0116** | 0.0122 | 0.0309 | 0.0132 |
| scarce | 0.0186 | **0.0152** | **0.0152** | 0.0154 | 0.0596 | 0.0172 |
| reynolds / random | 0.0271 | 0.0146 | **0.0144** | 0.0145 | 0.0360 | 0.0242 |
| reynolds / edge | 0.0271 | 0.0146 | 0.0146 | **0.0145** | 0.0379 | 0.0210 |
| aoa / random | 0.0182 | **0.0163** | **0.0163** | 0.0216 | 0.1490 | 0.0176 |
| aoa / edge | 0.0181 | **0.0163** | **0.0163** | 0.0216 | 0.1565 | 0.0180 |

### Drag, Cd: mean relative error on test

| Task / validation | Poly ridge | GP | GP capped | GP + linear | Boosted trees | MLP |
|---|---|---|---|---|---|---|
| full | 3.6% | 1.8% | 1.6% | 2.1% | 3.1% | **0.6%** |
| scarce | 6.0% | 5.7% | 5.4% | 6.0% | 7.8% | **1.9%** |
| reynolds / random | 6.5% | 4.8% | 9.7% | **3.3%** | 5.9% | 6.5% |
| reynolds / edge | 6.5% | 17.1% | 9.7% | 16.5% | **5.5%** | 6.7% |
| aoa / random | 2.8% | 2.1% | 2.1% | **2.1%** | 10.2% | 2.6% |
| aoa / edge | 2.8% | 2.4% | 2.4% | **2.1%** | 10.2% | 2.3% |

### Residual models: physics formula + learned correction

Instead of learning Cl or Cd from scratch, these models learn only what a simple formula gets wrong (formulas in `src/physics.py`):

- **Lift:** thin-airfoil theory, Cl ≈ 2π(α − α_L0), where α_L0 is each airfoil's zero-lift angle computed from its camber line. The plain 2πα (no camber term) was also tried.
- **Drag:** turbulent flat-plate friction on both sides, Cd ≈ 2 × 0.074 / Re^0.2. The model learns log(Cd / formula).

Same models, grids and selection as above. On its own, the lift formula is off by 0.06 on average and the drag formula by about 38%.

**Lift MAE on test, residual on 2π(α − α_L0)**

| Task / validation | Poly ridge | GP | GP capped | GP + linear | Boosted trees | MLP |
|---|---|---|---|---|---|---|
| full | 0.0068 | **0.0061** | 0.0061 | 0.0061 | 0.0120 | 0.0061 |
| scarce | 0.0095 | 0.0085 | 0.0085 | 0.0086 | 0.0244 | **0.0085** |
| reynolds / random | 0.0328 | 0.0071 | 0.0072 | **0.0071** | 0.0154 | 0.0153 |
| reynolds / edge | 0.0328 | 0.0071 | **0.0071** | 0.0071 | 0.0158 | 0.0112 |
| aoa / random | 0.0119 | **0.0104** | 0.0107 | 0.0105 | 0.0329 | 0.0158 |
| aoa / edge | 0.0119 | **0.0104** | 0.0107 | 0.0105 | 0.0337 | 0.0140 |

**Drag mean relative error on test, residual on flat-plate friction**

| Task / validation | Poly ridge | GP | GP capped | GP + linear | Boosted trees | MLP |
|---|---|---|---|---|---|---|
| full | 3.6% | 1.7% | 1.7% | 1.7% | 2.9% | **0.6%** |
| scarce | 6.0% | 5.7% | 5.4% | 6.0% | 6.8% | **2.1%** |
| reynolds / random | 6.6% | 3.1% | **2.8%** | 3.1% | 5.0% | 7.3% |
| reynolds / edge | 6.6% | 17.0% | 2.8% | **2.0%** | 4.8% | 10.0% |
| aoa / random | 2.8% | **2.0%** | 2.1% | 2.1% | 10.0% | 3.0% |
| aoa / edge | 2.8% | **2.0%** | 2.1% | 2.1% | 10.2% | 2.4% |

- **The camber-corrected lift formula about halves the lift error** of every GP on every task, and of the MLP inside the training range (full: 0.0132 → 0.0061). GPs and MLP now tie at 0.0061 on `full`. Plain 2πα barely helps, except for boosted trees in angle extrapolation.
- **Flat-plate friction stops the Re blow-up of GP + linear and GP capped** (reynolds / edge: 16.5% → 2.0% and 9.7% → 2.8%). It does not fix the plain GP, and it makes the MLP worse in Re extrapolation (6.7% → 10.0%).
- **Poly ridge gets worse on reynolds with the lift formula** (0.027 → 0.033). The smaller leftover makes validation pick a degree-4 polynomial, which shoots off at the ends of the Re range.

![Residual lift comparison](figures/residual/residual_lift.png)
![Residual drag comparison](figures/residual/residual_drag.png)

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

| Model | Fit | Prediction |
|---|---|---|
| Polynomial ridge | milliseconds | about 2 µs per case |
| GP | about 3 s | about 7 µs per case |
| MLP (Cl or Cd) | seconds to minutes per network on CPU | microseconds per case |
| Cp MLP | 1–12 s per final network on CPU | about 2 µs per case (256 points) |

For comparison, one AirfRANS simulation is a full RANS solve on a mesh of about 250,000 cells.

## Limitations

- Results hold only for NACA 4- and 5-digit airfoils, k-ω SST RANS, incompressible flow, Re 2–6 M and α −5° to 15°.
- No stall or strongly separated flow is in the data.
- The models take NACA parameters as inputs, so they cannot handle arbitrary shapes yet.
- Uncertainty estimates are not yet calibrated (planned).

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
- [ ] Ensembles and calibrated uncertainty
- [ ] Extrapolation and failure-mode analysis
- [ ] Cost accounting and write-up

## Citation

If you use the data, cite AirfRANS:

> F. Bonnet, J. A. Mazari, P. Cinnella, P. Gallinari. *AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier–Stokes Solutions.* NeurIPS 2022 Datasets and Benchmarks Track.
