# Surrogate models for 2D airfoil aerodynamics: accuracy, physics priors, uncertainty and failure modes

## Summary

Surrogate models for the lift coefficient, drag coefficient and surface pressure distribution of NACA airfoils were trained on the 1000 RANS simulations of AirfRANS. The models compared are polynomial ridge regression, Gaussian processes (GPs), gradient-boosted trees and multilayer perceptrons (MLPs). They are evaluated on interpolation, scarce data, and extrapolation in Reynolds number and angle of attack.

- **Physics priors.** Learning only the correction to thin-airfoil theory with camber, Cl ≈ 2π(α − α_L0), halves the lift error of all GPs and of the MLP. On the main test set the error drops from 0.012–0.013 to 0.006, which corresponds to about 0.05° in angle of attack. The prior has a larger effect than the choice of model.
- **Drag.** The MLP gives the lowest drag error inside the training range: 0.6% mean relative error, against 1.6% for the best GP. In Reynolds extrapolation it is 2–3× worse than a GP with a linear trend.
- **Surface pressure.** One network predicts Cp at 256 surface points with a mean error of 0.014. The lift integrated from the predicted Cp agrees with the lift integrated from the CFD Cp to within 0.016.
- **Uncertainty.** The spread of a 5-member MLP ensemble ranks errors better than the GP predictive standard deviation (rank correlation 0.51 against 0.31). The ensemble intervals are about 3× too narrow until rescaled on validation data.
- **Failure modes.** The wall shear stress (WSS) shows separated flow in 169 of the 1000 cases. All models fail 2–5× more often on these cases. A few separated training cases also degrade the MLP's drag prediction for nearby attached cases.
- **Cost.** One CFD run takes about 25 min on 16 cores. One surrogate prediction takes 1–150 µs on one core. The cost is dominated by the CFD runs for the training data, so a surrogate pays off after as many evaluated designs as training simulations (200–800).

---

## 1. Data and evaluation

**Dataset.** AirfRANS (Bonnet et al., NeurIPS 2022) contains 1000 steady, incompressible 2D RANS simulations with the k-ω SST turbulence model, solved with OpenFOAM:
- **Airfoils:** NACA 4- and 5-digit.
- **Flow conditions:** Re = 2–6 × 10⁶ and α = −5° to 15°.
- **Extracted quantities:** for each simulation, the integrated force coefficients (pressure and friction parts) and the ordered surface pressure distribution.

**Inputs.** Five quantities derived from the NACA designation, standardized inside each model:
- thickness, maximum camber, camber position;
- α in degrees and Re.

4-digit airfoils with position digit P = 0 are symmetric regardless of the camber digit (120 cases).

**Tasks.** The four official splits are used unchanged:

| Task | Train / test | Tests |
|---|---|---|
| full | 800 / 200 | new airfoils, same flow range |
| scarce | 200 / 200 | same, with 4× less data |
| reynolds | 504 (Re 3–5 M) / 496 (outside) | Reynolds extrapolation, both sides |
| aoa | 804 (α −2.5° to 12.5°) / 196 (outside) | angle extrapolation, both sides |

![Split coverage](figures/exploration/split_coverage.png)

**Model selection.** 10% of each training set is held out for validation, either at random or at the extremes of Re or α ("edge"). The edge set imitates the extrapolation required by the test set. Hyperparameters are selected by grid search on the validation score. The selected model is retrained on training and validation data and evaluated once on the test set.

**Metrics.**
- **Lift:** mean absolute error (MAE) in Cl. Relative error is not used because 42 cases have |Cl| < 0.05.
- **Drag:** mean relative error. Cd ranges from 0.0069 to 0.046, so all models fit log Cd.
- **Pressure:** MAE in Cp over all surface points, and the error of the lift obtained by integrating the predicted Cp.

## 2. Models

| Model | Details |
|---|---|
| Polynomial ridge | degree 1–4, ridge penalty 10⁻⁶–10⁻¹ |
| GP | RBF or Matérn-5/2 kernel with one length scale per input, plus a noise term |
| GP, capped | signal variance capped at 1, 10 or 100 (Section 3.1) |
| GP + linear | linear least-squares trend plus a GP on the residual; reverts to the trend far from the data |
| Gradient-boosted trees | scikit-learn histogram boosting; learning rate and leaf count tuned |
| MLP | PyTorch, SiLU, AdamW, batch size 64. Grid over width 64–256, depth 2–4, learning rate, weight decay and epoch budget (162 configurations). Fixed epoch budget with cosine learning-rate decay to zero |
| Cp network | one MLP with 256 outputs (Cp at 128 cosine-spaced stations per surface); MSE loss on Cp; 72 configurations |

**Residual targets.** As an alternative to the raw coefficient, the models learn the deviation from a classical estimate:
- **Lift:** Cl − 2π(α − α_L0). Here α_L0 is the thin-airfoil zero-lift angle computed from the camber line, e.g. −2.08° for the NACA 2412. The variant without camber, Cl − 2πα, was also tested.
- **Drag:** log(Cd / Cd_fp), with turbulent flat-plate friction on both surfaces, Cd_fp = 2 × 0.074 Re^−0.2.

On their own, these estimates deviate by 0.06 in Cl and by about 38% in Cd.

## 3. Results

### 3.1 Lift and drag

**Test MAE in Cl**

| Task / validation | Poly ridge | GP | GP + linear | Boosted trees | MLP | GP, residual | MLP ensemble, residual |
|---|---|---|---|---|---|---|---|
| full | 0.0144 | 0.0116 | 0.0122 | 0.0309 | 0.0132 | 0.0061 | **0.0054** |
| scarce | 0.0186 | 0.0152 | 0.0154 | 0.0596 | 0.0172 | 0.0085 | **0.0083** |
| reynolds / random | 0.0271 | 0.0146 | 0.0145 | 0.0360 | 0.0242 | **0.0071** | 0.0129 |
| reynolds / edge | 0.0271 | 0.0146 | 0.0145 | 0.0379 | 0.0210 | **0.0071** | 0.0112 |
| aoa / random | 0.0182 | 0.0163 | 0.0216 | 0.1490 | 0.0176 | **0.0104** | 0.0146 |
| aoa / edge | 0.0181 | 0.0163 | 0.0216 | 0.1565 | 0.0180 | **0.0104** | 0.0120 |

**Test mean relative error in Cd (%)**

| Task / validation | Poly ridge | GP | GP capped | GP + linear | Boosted trees | MLP | GP + linear, residual |
|---|---|---|---|---|---|---|---|
| full | 3.6 | 1.8 | 1.6 | 2.1 | 3.1 | **0.6** | 1.7 |
| scarce | 6.0 | 5.7 | 5.4 | 6.0 | 7.8 | **1.9** | 6.0 |
| reynolds / random | 6.5 | 4.8 | 9.7 | 3.3 | 5.9 | 6.5 | **3.1** |
| reynolds / edge | 6.5 | 17.1 | 9.7 | 16.5 | 5.5 | 6.7 | **2.0** |
| aoa / random | 2.8 | 2.1 | 2.1 | 2.1 | 10.2 | 2.6 | **2.1** |
| aoa / edge | 2.8 | 2.4 | 2.4 | 2.1 | 10.2 | 2.3 | **2.1** |

**Observations**
- **GPs give the lowest direct lift error** on all tasks, including the scarce task with 200 training cases.
- **Boosted trees predict a constant outside the training range.** Their lift error on the angle test set is about 10× that of the other models.
- **The MLP gives the lowest in-distribution drag error,** also with scarce data (1.9% against 5.4%), but not in Reynolds extrapolation.
- **The plain GP is unstable in Reynolds extrapolation.** Trained without the validation cases, its drag error on the Reynolds test set was 181% (random validation) and 721% (edge validation). The kernel signal variance had reached its upper bound. Capping the variance and retraining on training and validation data reduce the error. Still, the plain GP remains at 17% with edge validation, and individual low-Re cases are off by 250–570%.
- **The MLP training schedule affects reproducibility.** With a constant learning rate and early stopping, retraining the selected MLP gave test lift errors between 0.0127 and 0.0223 depending on the seed. With a fixed epoch budget and cosine decay, three seeds give 0.0126–0.0133.

### 3.2 Physics priors

![Residual lift](figures/residual/residual_lift.png)

**Lift.** Subtracting the camber-corrected thin-airfoil lift halves the error:
- **All GPs, on all tasks.** On the Reynolds test, for example, the error goes from 0.0146 to 0.0071.
- **The MLP inside the training range.** On full it goes from 0.0132 to 0.0061.

Without the camber term, the prior 2πα has little effect, except for boosted trees in angle extrapolation (0.157 → 0.040).

On the Reynolds task, poly ridge becomes worse with the prior (0.027 → 0.033). With the prior removing most of the signal, validation selects a degree-4 polynomial, which diverges at the ends of the Re range.

**Drag.** The flat-plate prior removes the Reynolds trend: the correlation of the target with log Re changes from −0.16 to 0.02. The effect is limited to Reynolds extrapolation:
- **GP + linear:** 16.5% → 2.0% (edge validation).
- **GP capped:** 9.7% → 2.8%.
- **Plain GP:** no change (17%).
- **MLP:** in Reynolds extrapolation the error increases (6.7% → 10.0%); in-distribution it is unchanged (0.6%).

![MLP vs baselines](figures/mlp_vs_baselines/mlp_vs_baselines.png)

### 3.3 Surface pressure

| Task / validation | Cp MAE | Lift from integrated Cp, MAE |
|---|---|---|
| full | 0.014 | 0.016 |
| scarce | 0.025 | 0.022 |
| reynolds (random / edge) | 0.027 / 0.025 | 0.029 / 0.021 |
| aoa (random / edge) | 0.029 / 0.026 | 0.020 / 0.018 |

- **Resampling:** reducing the CFD surface to 128 points per side changes the integrated lift by less than 2.5 × 10⁻⁴.
- **Leading edge:** the error is concentrated at the leading-edge suction peak. On the full test set, 77% of airfoils have their largest error within the first 2% of chord. The mean error there is 0.050, against 0.010 on the rest of the surface.
- **Integrated lift:** 0.016 error, against 0.012–0.013 for the direct lift models.
- **Worst case:** a 6.1%-camber airfoil at α = −3°. The model overpredicts the lower-surface suction peak by about 2.5 in Cp; few training cases have such a peak.

![Cp predictions](figures/cp/cp_predictions.png)

### 3.4 Uncertainty

Two uncertainty estimates are compared on the residual targets:
- **MLP ensemble:** 5 networks with the selected hyperparameters and different seeds; uncertainty is their standard deviation.
- **GPs:** the predictive standard deviation.

Intervals are evaluated assuming a Gaussian error distribution. The CFD data contains no noise, so the uncertainty represents model uncertainty only.

| Median over 12 task × target cases | Coverage of 90% intervals | Rank correlation of σ with error |
|---|---|---|
| MLP ensemble, raw | 61% | 0.51 |
| MLP ensemble, recalibrated | 92% | 0.51 |
| GPs, raw | 88% | 0.31 |
| GPs, recalibrated | 93% | 0.31 |

**Recalibration.** σ is multiplied by one factor per model and task: the factor that maximises the Gaussian likelihood on the validation set, using models trained on the training set only. The median factor is 3.3 for the MLP ensemble and 1.25 for the GPs.

**Behaviour of each method:**
- **MLP ensemble:** the members agree more than their accuracy justifies, but the spread identifies the harder cases.
- **GPs:** the lift σ is nearly constant (0.008–0.010) for all cases, including outside the training range. The intervals have the correct average width but do not identify unreliable predictions.

**Remaining limitations of the recalibration:**
- **Error distribution:** errors are heavy-tailed, so the calibration curves lie above the diagonal at low coverage and on it at 90%.
- **Validation size:** the scarce task has 20 validation cases (one factor of 13 leads to overcoverage).
- **Re extrapolation:** the MLP drag intervals remain too narrow (81% coverage), because the in-range validation cases do not represent extrapolation.

![Calibration](figures/uncertainty/calibration.png)

### 3.5 Extrapolation and failure modes

**Models analysed:** poly ridge, GP + linear, boosted trees and the MLP ensemble, all on residual targets.

**Failure criteria:** |ΔCl| > 0.03 for lift; relative Cd error > 10% for drag.

**Separation detection:** the WSS was recomputed from the raw AirfRANS fields. A case is classified as separated if the tangential WSS points upstream over more than 1% of the chord, excluding the first 5% of chord around the stagnation point.

![Extrapolation](figures/failure_modes/extrapolation.png)

**Error outside the training range:**
- **Reynolds: the error increases mainly towards low Re.**
  - MLP drag error: from about 0.8% to 3% at Re = 2 M.
  - Poly ridge: up to 10%.
  - GP + linear: 0.5–1% over the whole range.
- **Angle: the error increases above 12.5° and stays small below −2.5°.** Above 12.5°:
  - drag error reaches 27% for boosted trees, 5–6% for the MLP and 2.5% for GP + linear;
  - the lift errors of the MLP and GP approach the 0.03 limit at 14–15°.
- **Gaps inside the range:** on the scarce task, cases far from any training case have about twice the error of cases close to one.

**Separated flow.** The data contains no stall, but 169 cases show separated flow:
- trailing-edge separation on thicker airfoils above about 8°;
- lower-surface separation on thin cambered airfoils at negative α.

None of 50 randomly chosen reference cases is separated. The pressure share of drag (above 50%) is a weak indicator: 151 of the 268 flagged cases are separated, and 18 separated cases are not flagged.

![Separation](figures/failure_modes/separation.png)

| Fail rate, attached → separated (random validation) | Lift | Drag |
|---|---|---|
| GP + linear | 2% → 13% | 4% → 4% |
| MLP ensemble | 5% → 23% | 4% → 9% |
| Boosted trees | 11% → 51% | 9% → 36% |
| Poly ridge | 19% → 28% | 15% → 17% |

**Two failure mechanisms are associated with separation:**
1. **The separated case itself is mispredicted.** The two most extreme cases are 5–6% thick cambered airfoils at α ≈ −4.4°, with Cd = 0.035–0.046 (4–5× typical). All models predict about 0.009. The recalibrated uncertainty does not flag them; the errors exceed 80 σ.
2. **Separated training cases affect nearby attached cases.** The Reynolds training set contains 8 thin airfoils at negative α, some of them separated with high drag. At low Re, the MLP extends this pattern to attached airfoils. It predicts Cd ≈ 0.03–0.05 where the CFD gives 0.009 (300–500% error), while the other models predict about 0.01.

### 3.6 Cost

**CFD.** One AirfRANS simulation takes about 25 min on 16 cores of an AMD Threadripper 3960X (AirfRANS paper, Table 4).

**Surrogates.** Timed on one CPU core with 800 training cases, for a lift model plus a drag model:
- **Training:** 0.01 s (poly ridge) to 69 s (MLP ensemble).
- **Prediction:** 1–150 µs per case in batch, which is 10⁷–10⁹× faster than CFD.

**Break-even.** The cost is dominated by the CFD runs for the training data: 800 runs, about 330 h. A surrogate therefore pays off after about 800 evaluated designs, or 200 with the scarce training set. The scarce set reduces the data cost by 4×, at about 40% higher lift error (0.0085 against 0.006).

![Cost](figures/cost/cost.png)

## 4. Recommendations

- **Lift:** GP or GP + linear on the camber-corrected thin-airfoil residual. It ties with the MLP in-distribution, gives the lowest error in both extrapolation tasks, and trains in seconds.
- **Drag inside the training range:** MLP on log Cd (0.6%).
- **Drag with Reynolds extrapolation:** GP + linear on the flat-plate residual. The MLP is not reliable at low Re.
- **Uncertainty:** MLP ensemble recalibrated on validation data, to flag uncertain cases. Predictions near separated conditions (high α on thick airfoils, negative α on thin cambered airfoils) should be treated as unreliable regardless of the stated uncertainty.

## 5. Limitations and next steps

- **Scope:** NACA 4- and 5-digit airfoils, k-ω SST RANS, incompressible flow, Re = 2–6 M, α = −5° to 15°. The inputs are NACA parameters, so arbitrary geometries are not covered.
- **Separation:** separated flow is under-represented (17% of cases, few of them strong) and is not learned reliably by any model. Possible next steps are a separation classifier, additional data near the separation boundary, or pressure-gradient features.
- **Statistics:** one seed and one split per task. Differences below about 10% between models are not significant. The MLP seed check (Section 3.1) is the only seed study.
- **Intervals:** Gaussian intervals do not represent the heavy-tailed errors. Conformal or quantile-based intervals are a possible next step.
- **CFD cost:** taken from the AirfRANS paper, not measured, and without meshing.

## Reproducibility

Code, configurations and result tables are in this repository. The [README](README.md) lists the commands in order. All training runs are logged to a local MLflow store, and all model choices are recorded in `configs/`.

**Reference.** F. Bonnet, J. A. Mazari, P. Cinnella, P. Gallinari. *AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier–Stokes Solutions.* NeurIPS 2022 Datasets and Benchmarks Track.
