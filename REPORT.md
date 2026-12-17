# Surrogate models for 2D airfoil aerodynamics: accuracy, physics priors, uncertainty and failure modes

**Summary.** I trained and compared fast surrogates for the lift coefficient, drag coefficient and surface pressure distribution of NACA airfoils, using the 1000 RANS simulations of AirfRANS. The models are a polynomial, Gaussian processes, gradient-boosted trees and neural networks. They are tested for interpolation, for data scarcity, and for extrapolation in Reynolds number and angle of attack.

- **Physics priors matter more than model choice for lift.** The models learn only the correction to thin-airfoil theory with a camber term, Cl ≈ 2π(α − α_L0). This halves the lift error of every GP and of the MLP. On the main test set the error drops from 0.012–0.013 to 0.006, the lift change from about 0.05° of angle of attack.
- **Neural networks win on drag inside the training range;** they lose to GPs in extrapolation. The MLP predicts Cd to 0.6% mean relative error, against 1.6% for the best GP. When extrapolating in Reynolds number it is 2–3× worse than a GP with a linear trend.
- **The predicted pressure is physically consistent.** One network predicts Cp at 256 surface points (mean error 0.014). Integrating that pressure gives lift within 0.016 of the integrated CFD pressure.
- **MLP ensembles find the risky cases; GPs give honest error bars.** A 5-network ensemble's uncertainty ranks errors better than the GP's (rank correlation 0.51 against 0.31). However, its intervals are about 3× too narrow until rescaled on validation data.
- **Most failures are separated flow.** A wall-shear check finds separation in 169 of the 1000 cases. Every model fails 2–5× more often on them, and a few separated training cases mislead the MLP about attached flow nearby.
- **Cost:** about 25 min of CFD on 16 cores per case, against about 1–150 µs per surrogate prediction on one core. Building the training set is the only real cost: the surrogate pays off after as many designs as it took simulations to train it (200–800).

---

## 1. Data and evaluation protocol

**Dataset.** AirfRANS (Bonnet et al., NeurIPS 2022) contains 1000 steady, incompressible 2D RANS simulations with the k-ω SST turbulence model, solved with OpenFOAM:
- **Airfoils:** NACA 4- and 5-digit.
- **Flow conditions:** Reynolds number 2–6 × 10⁶ and angle of attack −5° to 15°.
- **Extracted quantities:** for each simulation, the integrated force coefficients (split into pressure and friction parts) and the ordered surface pressure distribution.

**Inputs.** Five numbers, all derived from the NACA designation:
- thickness, maximum camber, camber position;
- α in degrees and Re.

They are standardized inside each model. One subtlety: 4-digit airfoils with position digit P = 0 are symmetric whatever their camber digit says (120 such cases).

**Tasks.** The four official AirfRANS splits are used unchanged. Each asks a different question:

| Task | Train / test | Question |
|---|---|---|
| full | 800 / 200 | new airfoils, same flow range |
| scarce | 200 / 200 | the same with 4× less data |
| reynolds | 504 (Re 3–5 M) / 496 (outside) | Reynolds extrapolation, both sides |
| aoa | 804 (α −2.5° to 12.5°) / 196 (outside) | angle extrapolation, both sides |

![Split coverage](figures/exploration/split_coverage.png)

**Model selection.** 10% of each training set is held out for validation. Two kinds of validation set are compared:
- **random:** a random 10%.
- **edge:** the most extreme Re or α cases, imitating the extrapolation the test set asks for.

Hyperparameters are chosen by grid search on the validation score. The chosen model is then retrained on train + validation and scored once on the test set.

**Metrics.**
- **Lift:** mean absolute error (MAE) in Cl. Relative error is meaningless near Cl = 0; 42 cases have |Cl| < 0.05.
- **Drag:** mean relative error. Drag spans a factor of almost seven (Cd 0.0069–0.046), so all models fit log Cd.
- **Pressure:** MAE in Cp over all surface points, plus the error of the lift obtained by integrating the predicted pressure.

## 2. Models

| Model | Details |
|---|---|
| Polynomial ridge | degree 1–4, ridge penalty 10⁻⁶–10⁻¹ |
| Gaussian process (GP) | RBF or Matérn-5/2 kernel with one length scale per input, plus a small noise term |
| GP, capped | signal variance capped at 1, 10 or 100 (see §3.1) |
| GP + linear | linear least-squares trend plus a GP on the residual; far from data it falls back to the trend |
| Gradient-boosted trees | scikit-learn histogram boosting; learning rate and leaf count tuned |
| MLP | PyTorch, SiLU, AdamW, batch 64. Grid: width 64–256, depth 2–4, learning rate, weight decay and epoch budget (162 configurations; 72 for the Cp network). Fixed epoch budget with cosine learning-rate decay to zero |
| Cp network | one MLP predicting 256 values: Cp at 128 cosine-spaced chord stations on each surface; MSE loss on raw Cp |

**Residual targets (physics priors).** Instead of the raw coefficient, a model can learn the correction to a classical formula:
- **Lift:** Cl − 2π(α − α_L0). Here α_L0 is the thin-airfoil zero-lift angle, computed from each airfoil's camber line (for example −2.08° for the NACA 2412). The camber-free version Cl − 2πα was also tested.
- **Drag:** log(Cd / Cd_fp), where Cd_fp = 2 × 0.074 Re^−0.2 is turbulent flat-plate friction on both surfaces.

On their own, these formulas are off by 0.06 in Cl and by about 38% in Cd.

## 3. Results

### 3.1 Lift and drag

**Test MAE in Cl**

| Task / validation | Poly ridge | GP | GP + linear | Boosted trees | MLP | **GP, residual** | **MLP ensemble, residual** |
|---|---|---|---|---|---|---|---|
| full | 0.0144 | 0.0116 | 0.0122 | 0.0309 | 0.0132 | 0.0061 | **0.0054** |
| scarce | 0.0186 | 0.0152 | 0.0154 | 0.0596 | 0.0172 | 0.0085 | **0.0083** |
| reynolds / random | 0.0271 | 0.0146 | 0.0145 | 0.0360 | 0.0242 | **0.0071** | 0.0129 |
| reynolds / edge | 0.0271 | 0.0146 | 0.0145 | 0.0379 | 0.0210 | **0.0071** | 0.0112 |
| aoa / random | 0.0182 | 0.0163 | 0.0216 | 0.1490 | 0.0176 | **0.0104** | 0.0146 |
| aoa / edge | 0.0181 | 0.0163 | 0.0216 | 0.1565 | 0.0180 | **0.0104** | 0.0120 |

**Test mean relative error in Cd (%)**

| Task / validation | Poly ridge | GP | GP capped | GP + linear | Boosted trees | **MLP** | GP + linear, residual |
|---|---|---|---|---|---|---|---|
| full | 3.6 | 1.8 | 1.6 | 2.1 | 3.1 | **0.6** | 1.7 |
| scarce | 6.0 | 5.7 | 5.4 | 6.0 | 7.8 | **1.9** | 6.0 |
| reynolds / random | 6.5 | 4.8 | 9.7 | 3.3 | 5.9 | 6.5 | **3.1** |
| reynolds / edge | 6.5 | 17.1 | 9.7 | 16.5 | 5.5 | 6.7 | **2.0** |
| aoa / random | 2.8 | 2.1 | 2.1 | 2.1 | 10.2 | 2.6 | **2.1** |
| aoa / edge | 2.8 | 2.4 | 2.4 | 2.1 | 10.2 | 2.3 | **2.1** |

**Observations**
- **Lift is a smooth function of the five inputs.** GPs are the best direct lift models on every task, even with 200 training cases.
- **Boosted trees cannot extrapolate.** Outside the training range their prediction is flat, which gives about 10× the lift error of the other models on the angle test set.
- **The MLP is by far the best drag model in-distribution,** including with scarce data (1.9% against 5.4%). It is not the best in Reynolds extrapolation.
- **GP blow-up in Re extrapolation.** Trained without the validation cases, the GP's drag error on the Reynolds test reached 181% (random validation) and 721% (edge validation). The kernel's signal variance had run to its bound, producing large swings outside the data. Two things help: capping the variance and retraining on train + validation (§2). Still, the plain GP remains at 17% with edge validation, and single low-Re cases are off by 250–570%.
- **The MLP needed a fixed training schedule.** With a constant learning rate and early stopping, retraining the selected MLP changed its test lift error from 0.0127 to 0.0223 depending on the random seed. With a fixed epoch budget and cosine decay, three seeds land within 0.0126–0.0133.

### 3.2 Physics priors

![Residual lift](figures/residual/residual_lift.png)

**Lift.** Subtracting the camber-corrected thin-airfoil lift roughly halves the error:
- **Every GP, on every task.** On the Reynolds test, for example, the error goes from 0.0146 to 0.0071.
- **The MLP inside the training range.** On full it goes from 0.0132 to 0.0061.

The camber term is essential: plain 2πα leaves most of the camber effect to the model and barely helps, except for boosted trees in angle extrapolation (0.157 → 0.040).

There is one regression. On the Reynolds task, poly ridge gets worse with the prior (0.027 → 0.033): with less signal left, validation picks a degree-4 polynomial, and it diverges at the ends of the Re range.

**Drag.** The flat-plate prior removes the Reynolds-number trend: the correlation of the target with log Re drops from −0.16 to 0.02. It mostly helps where models had to extrapolate in Re:
- **GP + linear:** 16.5% → 2.0% (reynolds, edge validation).
- **GP capped:** 9.7% → 2.8%.
- **Plain GP:** no change (17%).
- **MLP:** worse in Re extrapolation (6.7% → 10.0%), unchanged in-distribution (0.6%).

![MLP vs baselines](figures/mlp_vs_baselines/mlp_vs_baselines.png)

### 3.3 Surface pressure

| Task / validation | Cp MAE | Lift from integrated Cp, MAE |
|---|---|---|
| full | 0.014 | 0.016 |
| scarce | 0.025 | 0.022 |
| reynolds (random / edge) | 0.027 / 0.025 | 0.029 / 0.021 |
| aoa (random / edge) | 0.029 / 0.026 | 0.020 / 0.018 |

- **Resampling is not a limitation.** Resampling the CFD surface to 128 points per side changes the integrated lift by less than 2.5 × 10⁻⁴.
- **Error is concentrated at the leading-edge suction peak.** On the full test set, 77% of airfoils have their worst point within the first 2% of chord. The mean error there is 0.050, against 0.010 elsewhere.
- **The physics check passes.** Integrating the predicted pressure gives lift within 0.016, against 0.012–0.013 for the models that predict lift directly. So the pressure field is consistent with the forces, at a small cost in lift accuracy.
- **Worst case:** a 6.1%-camber airfoil at α = −3°. The model overpredicts a lower-surface suction peak by about 2.5 in Cp; such peaks are rare in the training set.

![Cp predictions](figures/cp/cp_predictions.png)

### 3.4 Uncertainty

The comparison covers two uncertainty sources, both on the residual targets:
- **MLP ensemble:** 5 networks with the selected settings and different seeds; uncertainty = their standard deviation.
- **GPs:** the GP's own predictive standard deviation.

The intervals are evaluated as Gaussian. Because CFD data has no noise, this uncertainty describes the model's lack of knowledge only.

| Median over 12 task × target cases | 90% interval contains | Rank correlation of uncertainty with error |
|---|---|---|
| MLP ensemble, raw | 61% | 0.51 |
| MLP ensemble, rescaled on validation | 92% | 0.51 |
| GPs, raw | 88% | 0.31 |
| GPs, rescaled on validation | 93% | 0.31 |

**How recalibration works.** One factor per model and task multiplies σ: the factor that maximises the Gaussian likelihood on the validation set, using models trained on train only. The MLP ensemble needs a median factor of 3.3, while the GPs need 1.25.

**Each model's weakness:**
- **The ensemble's members agree too much,** but where they disagree is informative.
- **The GP's lift uncertainty is nearly constant** (σ ≈ 0.008–0.010 for every case, even outside the training range). Its intervals have the right width on average but say little about which predictions to distrust.

**What one factor cannot fix:**
- **Shape of the error distribution:** errors are heavy-tailed, so the calibration curves sit above the diagonal at low coverage and on it at 90%.
- **Small validation sets:** the scarce task has only 20 validation cases (one factor of 13 overshoots).
- **Re extrapolation:** the MLP's drag intervals stay too narrow (81% coverage), because in-range validation cases don't show how it extrapolates.

![Calibration](figures/uncertainty/calibration.png)

### 3.5 Extrapolation and failure modes

**Models analysed:** poly ridge, GP + linear, boosted trees and the MLP ensemble, all on residual targets.

**Failure limits:** |ΔCl| > 0.03 for lift; relative Cd error > 10% for drag.

**Separation detection.** I recomputed the wall shear stress from the raw AirfRANS fields. A case counts as separated if the tangential shear points upstream over more than 1% of the chord, ignoring the first 5% of chord around the leading-edge stagnation point.

![Extrapolation](figures/failure_modes/extrapolation.png)

**How error grows outside the training range:**
- **Reynolds: low Re is the hard side.**
  - The MLP's drag error grows from about 0.8% to 3% at 2 M.
  - Poly ridge reaches 10%.
  - GP + linear stays at 0.5–1% throughout.
- **Angle: high α is the hard side; below −2.5° is harmless.** Above 12.5°:
  - boosted trees reach 27% drag error;
  - the MLP reaches 5–6%;
  - GP + linear reaches 2.5%;
  - lift errors of the MLP and GP approach the 0.03 limit at 14–15°.
- **Gaps inside the range:** on the scarce task, cases far from any training case have about 2× the error of close ones.

**Separated flow.** The data has no stall, but 169 cases have separated flow:
- trailing-edge separation on thicker airfoils above about 8°;
- lower-surface separation on thin cambered airfoils at negative α.

None of the 50 random reference cases is separated. The pressure share of drag (pressure drag above 50% of total) is only a rough indicator: 151 of the 268 flagged cases are separated, and 18 separated cases are not flagged.

![Separation](figures/failure_modes/separation.png)

| Fail rate, attached → separated (random validation) | Lift | Drag |
|---|---|---|
| GP + linear | 2% → 13% | 4% → 4% |
| MLP ensemble | 5% → 23% | 4% → 9% |
| Boosted trees | 11% → 51% | 9% → 36% |
| Poly ridge | 19% → 28% | 15% → 17% |

**Two kinds of separation failure:**
1. **The separated case itself is mispredicted.** The two most extreme cases are 5–6% thick cambered airfoils at α ≈ −4.4°, with Cd 0.035–0.046 (4–5× normal). Every model predicts about 0.009. The recalibrated uncertainty does not flag them: they lie 80+ standard deviations away.
2. **Separated training cases contaminate their neighbours.** The Reynolds training set contains only 8 thin airfoils at negative α, and some are the separated high-drag cases. At low Re, the MLP extrapolates that pattern onto ordinary attached airfoils. It predicts Cd ≈ 0.03–0.05 where the truth is 0.009 (300–500% error), while the other three models predict about 0.01.

### 3.6 Cost

**CFD.** One AirfRANS simulation takes about 25 min on 16 cores of an AMD Threadripper 3960X (AirfRANS paper, Table 4).

**Surrogates.** Timed on one CPU core, trained on 800 cases, each surrogate needing a lift and a drag model:
- **Training:** 0.01 s (poly ridge) to 69 s (MLP ensemble).
- **Prediction:** 1–150 µs per case in batch, which is 10⁷–10⁹× faster than CFD.

**Break-even.** The only significant cost is generating the training data: 800 runs, about 330 h. The surrogate therefore pays off after about 800 evaluated designs, or 200 with the scarce training set. The scarce set gives 4× cheaper data at about 40% higher lift error (0.0085 against 0.006).

![Cost](figures/cost/cost.png)

## 4. Recommendations

- **Lift:** GP or GP + linear on the camber-corrected thin-airfoil residual. It is the most accurate in-distribution (tied with the MLP), the best in both extrapolation tasks, and needs only seconds of training.
- **Drag inside the training range:** the MLP on log Cd, 0.6% error.
- **Drag with any Reynolds extrapolation:** GP + linear on the flat-plate residual. The MLP is unsafe at low Re.
- **When error bars are needed:** an MLP ensemble rescaled on validation data, to flag risky cases. Treat any prediction near separated conditions (high α on thick airfoils; negative α on thin cambered airfoils) as unreliable regardless of the stated uncertainty.

## 5. Limitations and next steps

- **Narrow scope:** NACA 4/5-digit airfoils, k-ω SST RANS, incompressible flow, Re 2–6 M, α −5° to 15°. Inputs are NACA parameters, so arbitrary shapes are out of scope.
- **Separation is under-represented** (17% of cases, few of them strong). No model learns it reliably. A separation classifier, more data near the separation boundary, or features describing the pressure gradient would be the next things to try.
- **Single seed and single split per task;** differences below about 10% between models should not be over-interpreted. The MLP seed check (§3.1) is the only seed study.
- **Gaussian intervals** misrepresent heavy-tailed errors. Conformal prediction or quantile-based intervals would be the natural next step.
- **The CFD cost is taken from the AirfRANS paper,** not measured, and excludes meshing.

## Reproducibility

All code, configurations and result tables are in this repository. The [README](README.md) lists the commands in order. Every training run is logged to a local MLflow store, and all model choices are recorded in `configs/`.

**Reference.** F. Bonnet, J. A. Mazari, P. Cinnella, P. Gallinari. *AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier–Stokes Solutions.* NeurIPS 2022 Datasets and Benchmarks Track.
