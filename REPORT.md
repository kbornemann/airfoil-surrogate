# Surrogate models for 2D airfoil aerodynamics: accuracy, physics priors, uncertainty and failure modes

## Abstract

**Background.** Computational fluid dynamics (CFD) of airfoils resolves lift, drag and surface pressure accurately, but each steady RANS simulation in the AirfRANS dataset takes about 25 min on 16 CPU cores. Surrogate models can replace the solver when many designs need to be evaluated. Their value depends on how they behave outside the training data, whether their uncertainty estimates can be trusted and where they fail.

**Methods.** Polynomial ridge regression, Gaussian processes (GPs), gradient-boosted trees and multilayer perceptrons (MLPs) were trained on the 1000 AirfRANS simulations. Five inputs (thickness, maximum camber, camber position, angle of attack and Reynolds number) were mapped to the lift coefficient, the drag coefficient and the surface pressure distribution. The models were evaluated on four tasks: interpolation, scarce data, Reynolds extrapolation and angle-of-attack extrapolation. Physics priors from thin-airfoil theory and flat-plate friction were tested, MLP ensembles were compared with GP uncertainty and separated flow was detected from the wall shear stress (WSS).

**Results.** Learning only the correction to thin-airfoil theory with camber halved the lift error of all GPs and of the MLP (0.012–0.013 to 0.006 on the main test set). The MLP gave the lowest drag error inside the training range (0.6% against 1.6% for the best GP), but was 2–3× worse than a GP with a linear trend in Reynolds extrapolation. A single network predicted the surface pressure with a mean error of 0.014, and the lift integrated from it agreed with the CFD within 0.016. The spread of a 5-member MLP ensemble ranked errors better than the GP standard deviation (rank correlation 0.51 against 0.31), but its intervals were about 3× too narrow before recalibration. Separated flow occurred in 169 of the 1000 cases, and all models failed 2–5× more often on these cases.

**Conclusions.** For lift, the physics prior had a larger effect than the choice of model. Separated flow is the main failure mode and is not captured by the uncertainty estimates. Training takes seconds and prediction takes microseconds, so the cost is dominated by the CFD runs for the training data: a surrogate pays off after as many evaluated designs as training simulations (200–800).

---

## 1. Data and evaluation

AirfRANS (Bonnet et al., NeurIPS 2022) contains 1000 steady, incompressible 2D RANS simulations of NACA 4- and 5-digit airfoils, computed with OpenFOAM and the k-ω SST turbulence model. The Reynolds number ranges from 2 to 6 × 10⁶ and the angle of attack from −5° to 15°. For each simulation, the integrated force coefficients (split into pressure and friction contributions) and the ordered surface pressure distribution were extracted.

The inputs were five quantities derived from the NACA designation: thickness, maximum camber, camber position, α in degrees and Re. Each model standardized its inputs internally. 4-digit airfoils with position digit P = 0 were treated as symmetric regardless of the camber digit (120 cases).

The four official splits were used unchanged (Figure 1):

| Task | Train / test | Tests |
|---|---|---|
| full | 800 / 200 | new airfoils, same flow range |
| scarce | 200 / 200 | same, with 4× less data |
| reynolds | 504 (Re 3–5 M) / 496 (outside) | Reynolds extrapolation, both sides |
| aoa | 804 (α −2.5° to 12.5°) / 196 (outside) | angle extrapolation, both sides |

![Split coverage](figures/exploration/split_coverage.png)

*__Figure 1. Data splits.__ Training and test cases of each official split in the (Re, α) plane. The reynolds and aoa tasks test both sides of the training range.*

For model selection, 10% of each training set was held out, either at random or at the extremes of Re or α ("edge" validation, which imitates the extrapolation required by the test set). Hyperparameters were selected by grid search on the validation score. The selected model was then retrained on training and validation data and evaluated once on the test set.

Lift was scored by the mean absolute error (MAE) in Cl, since relative errors are undefined near Cl = 0 (42 cases have |Cl| < 0.05). Drag was scored by the mean relative error. Because Cd ranges from 0.0069 to 0.046, all models fitted log Cd. Surface pressure was scored by the MAE in Cp over all surface points and by the error of the lift obtained by integrating the predicted Cp.

## 2. Models

| Model | Details |
|---|---|
| Polynomial ridge | degree 1–4, ridge penalty 10⁻⁶–10⁻¹ |
| GP | RBF or Matérn-5/2 kernel with one length scale per input, plus a noise term |
| GP, capped | signal variance capped at 1, 10 or 100 (Section 3.1) |
| GP + linear | linear least-squares trend plus a GP on the residual; reverts to the trend far from the data |
| Gradient-boosted trees | scikit-learn histogram boosting; learning rate and leaf count tuned |
| MLP | PyTorch, SiLU, AdamW, batch size 64; grid over width 64–256, depth 2–4, learning rate, weight decay and epoch budget (162 configurations); fixed epoch budget with cosine learning-rate decay to zero |
| Cp network | one MLP with 256 outputs (Cp at 128 cosine-spaced stations per surface); MSE loss on Cp; 72 configurations |

In addition to the raw coefficients, the models were trained on residual targets, the deviation from a classical estimate. For lift, the target was Cl − 2π(α − α_L0), where α_L0 is the thin-airfoil zero-lift angle computed from the camber line (e.g. −2.08° for the NACA 2412). A variant without camber, Cl − 2πα, was also tested. For drag, the target was log(Cd / Cd_fp), with turbulent flat-plate friction on both surfaces, Cd_fp = 2 × 0.074 Re^−0.2. On their own, these estimates deviate from the CFD by 0.06 in Cl and by about 38% in Cd.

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

Among the models trained on the raw coefficients, the GPs gave the lowest lift error on all tasks, including the scarce task with 200 training cases. Boosted trees predicted a constant outside the training range, which led to about 10× the lift error of the other models on the angle test set. The MLP gave the lowest drag error inside the training range, also with scarce data (1.9% against 5.4%), but not in Reynolds extrapolation.

The plain GP was unstable in Reynolds extrapolation. Trained without the validation cases, its drag error on the Reynolds test set reached 181% (random validation) and 721% (edge validation), because the kernel signal variance had reached its upper bound. Capping the variance and retraining on training and validation data reduced the error. The plain GP still reached 17% with edge validation, and individual low-Re cases were off by 250–570%.

The MLP training schedule affected reproducibility. With a constant learning rate and early stopping, retraining the selected MLP gave test lift errors between 0.0127 and 0.0223 depending on the seed. With a fixed epoch budget and cosine decay, three seeds gave 0.0126–0.0133.

### 3.2 Physics priors

![Residual lift](figures/residual/residual_lift.png)

*__Figure 2. Physics priors for lift.__ Test MAE in Cl per model and task for the raw target, the residual on 2πα and the residual on 2π(α − α_L0). The camber-corrected prior reduces the error of every GP and of the MLP inside the training range.*

Subtracting the camber-corrected thin-airfoil lift halved the error of all GPs on all tasks (e.g. 0.0146 to 0.0071 on the Reynolds test) and of the MLP inside the training range (0.0132 to 0.0061 on full). Without the camber term, the prior 2πα had little effect, except for boosted trees in angle extrapolation (0.157 to 0.040). One exception was poly ridge on the Reynolds task, which became worse with the prior (0.027 to 0.033). With most of the signal removed, validation selected a degree-4 polynomial, which diverged at the ends of the Re range.

The flat-plate prior removed the Reynolds trend from the drag target: its correlation with log Re changed from −0.16 to 0.02. The prior mainly affected Reynolds extrapolation (edge validation). GP + linear improved from 16.5% to 2.0% and GP capped from 9.7% to 2.8%, while the plain GP remained at 17%. For the MLP, the error in Reynolds extrapolation increased (6.7% to 10.0%), while the in-distribution error was unchanged (0.6%).

![MLP vs baselines](figures/mlp_vs_baselines/mlp_vs_baselines.png)

*__Figure 3. MLP against the baseline models.__ Test error per task for lift (top) and drag (bottom), with residual targets (filled) and raw targets (open). The MLP leads for drag inside the training range, while the GPs lead in extrapolation.*

### 3.3 Surface pressure

| Task / validation | Cp MAE | Lift from integrated Cp, MAE |
|---|---|---|
| full | 0.014 | 0.016 |
| scarce | 0.025 | 0.022 |
| reynolds (random / edge) | 0.027 / 0.025 | 0.029 / 0.021 |
| aoa (random / edge) | 0.029 / 0.026 | 0.020 / 0.018 |

Resampling the CFD surface to 128 points per side changed the integrated lift by less than 2.5 × 10⁻⁴, so the resolution did not limit the model. The error was concentrated at the leading-edge suction peak (Figure 4). On the full test set, 77% of airfoils had their largest error within the first 2% of chord, with a mean error of 0.050 there against 0.010 on the rest of the surface. The lift integrated from the predicted Cp had an error of 0.016, compared with 0.012–0.013 for the direct lift models. The largest error occurred for a 6.1%-camber airfoil at α = −3°, where the model overpredicted a lower-surface suction peak by about 2.5 in Cp. Few training cases contain such a peak.

![Cp predictions](figures/cp/cp_predictions.png)

*__Figure 4. Surface pressure predictions.__ Predicted (dashed) and CFD (solid) Cp for a typical, a poor and the worst test case, with a zoom on the leading edge below. Most of the error sits at the suction peak.*

### 3.4 Uncertainty

Two uncertainty estimates were compared on the residual targets: the standard deviation of a 5-member MLP ensemble (selected hyperparameters, different seeds) and the GP predictive standard deviation. Intervals were evaluated assuming Gaussian errors. Since the CFD data contains no noise, the uncertainty represents model uncertainty only.

| Median over 12 task × target cases | Coverage of 90% intervals | Rank correlation of σ with error |
|---|---|---|
| MLP ensemble, raw | 61% | 0.51 |
| MLP ensemble, recalibrated | 92% | 0.51 |
| GPs, raw | 88% | 0.31 |
| GPs, recalibrated | 93% | 0.31 |

For recalibration, σ was multiplied by one factor per model and task, chosen to maximise the Gaussian likelihood on the validation set with models trained on the training set only. The median factor was 3.3 for the MLP ensemble and 1.25 for the GPs (Figure 5).

The two methods failed in different ways. The ensemble members agreed more closely than their accuracy justified, but their spread identified the harder cases. The GP lift σ was nearly constant (0.008–0.010) for all cases, including outside the training range, so its intervals had the correct average width but did not identify unreliable predictions.

A single factor could not correct three effects. First, the errors were heavy-tailed, so the calibration curves lay above the diagonal at low coverage and on it at 90%. Second, the scarce task had only 20 validation cases, and one factor of 13 led to overcoverage. Third, the MLP drag intervals in Reynolds extrapolation remained too narrow (81% coverage), because the in-range validation cases did not represent extrapolation.

![Calibration](figures/uncertainty/calibration.png)

*__Figure 5. Calibration of the uncertainty estimates.__ Observed against promised interval coverage before (dotted) and after (solid) recalibration. After rescaling, both methods are close to the diagonal at 90%.*

### 3.5 Extrapolation and failure modes

This analysis covered poly ridge, GP + linear, boosted trees and the MLP ensemble, all on residual targets. A test case was counted as a failure if |ΔCl| > 0.03 or the relative Cd error exceeded 10%. To detect separated flow, the WSS was recomputed from the raw AirfRANS fields. A case was classified as separated if the tangential WSS pointed upstream over more than 1% of the chord, excluding the first 5% of chord around the stagnation point.

![Extrapolation](figures/failure_modes/extrapolation.png)

*__Figure 6. Error outside the training range.__ Median test error against the distance beyond the training range in Re (left) and α (right). Errors grow towards low Re and high α, while GP + linear stays closest to its in-range error.*

In Reynolds extrapolation, the error increased mainly towards low Re (Figure 6). The MLP drag error grew from about 0.8% to 3% at Re = 2 M, and poly ridge reached 10%, while GP + linear stayed at 0.5–1% over the whole range. In angle extrapolation, the error increased above 12.5° and stayed small below −2.5°. Above 12.5°, the drag error reached 27% for boosted trees, 5–6% for the MLP and 2.5% for GP + linear, and the lift errors of the MLP and GP approached the 0.03 limit at 14–15°. Gaps inside the range also mattered: on the scarce task, cases far from any training case had about twice the error of cases close to one.

The data contains no stall, but 169 cases showed separated flow (Figure 7). These were trailing-edge separation on thicker airfoils above about 8°, and lower-surface separation on thin cambered airfoils at negative α. None of 50 randomly chosen reference cases was separated. The pressure share of drag was a weak indicator: of the 268 cases where pressure drag exceeded 50% of the total, 151 were separated, and 18 separated cases were not flagged.

![Separation](figures/failure_modes/separation.png)

*__Figure 7. Separated flow.__ Left: separated cases in the (α, thickness) plane. Right: fail rates for attached (open) and separated (filled) cases. All models fail more often on separated flow.*

| Fail rate, attached → separated (random validation) | Lift | Drag |
|---|---|---|
| GP + linear | 2% → 13% | 4% → 4% |
| MLP ensemble | 5% → 23% | 4% → 9% |
| Boosted trees | 11% → 51% | 9% → 36% |
| Poly ridge | 19% → 28% | 15% → 17% |

Two failure mechanisms associated with separation were identified. In the first, the separated case itself was mispredicted. The two most extreme cases were 5–6% thick cambered airfoils at α ≈ −4.4°, with Cd = 0.035–0.046, 4–5× the typical value. All models predicted about 0.009, and the recalibrated uncertainty did not flag them (errors above 80 σ). In the second, separated training cases affected nearby attached cases. The Reynolds training set contains 8 thin airfoils at negative α, some of them separated with high drag. At low Re, the MLP extended this pattern to attached airfoils and predicted Cd ≈ 0.03–0.05 where the CFD gives 0.009 (300–500% error), while the other models predicted about 0.01.

### 3.6 Cost

One AirfRANS simulation takes about 25 min on 16 cores of an AMD Threadripper 3960X (AirfRANS paper, Table 4). On one CPU core with 800 training cases, training a lift and a drag model took between 0.01 s (poly ridge) and 69 s (MLP ensemble). Prediction took 1–150 µs per case in batch mode, 10⁷–10⁹× faster than the CFD (Figure 8).

The cost was therefore dominated by the CFD runs for the training data: 800 runs, or about 330 h. A surrogate pays off after about 800 evaluated designs, or 200 with the scarce training set. The scarce set reduces the data cost by 4× at about 40% higher lift error (0.0085 against 0.006).

![Cost](figures/cost/cost.png)

*__Figure 8. Cost of CFD and surrogates.__ Left: total compute time against the number of evaluated designs. Middle: training time. Right: prediction time per case. The break-even equals the number of training simulations.*

## 4. Discussion

This work compared classical and neural surrogates for 2D airfoil aerodynamics on accuracy, extrapolation, uncertainty and cost. For lift, the camber-corrected thin-airfoil prior had a larger effect than the choice of model. It leaves the models a smaller, smoother correction to learn, which explains why GPs, the MLP and poly ridge reached similar errors inside the training range. Outside the range, GP + linear on this residual gave the lowest error on both extrapolation tasks and trains in seconds, which makes it the recommended lift model.

For drag, the MLP on log Cd is the most accurate model inside the training range (0.6%). In Reynolds extrapolation it is not reliable, and GP + linear on the flat-plate residual should be used instead. The flat-plate prior helps here because it provides the Reynolds trend that the models otherwise have to extrapolate from the data.

When uncertainty estimates are needed, an MLP ensemble recalibrated on validation data is the better choice for flagging uncertain cases, since its spread follows the error more closely than the GP standard deviation. Neither method detects the separated cases. Predictions near separated conditions, at high α on thick airfoils and at negative α on thin cambered airfoils, should therefore be treated as unreliable regardless of the stated uncertainty.

The study has several limitations, which point to future work. The results apply to NACA 4- and 5-digit airfoils, k-ω SST RANS, incompressible flow, Re = 2–6 M and α = −5° to 15°, and the NACA-parameter inputs do not cover arbitrary geometries. Separated flow is under-represented (17% of cases, few of them strong) and was not learned reliably by any model. A separation classifier, additional data near the separation boundary or pressure-gradient features could address this. Each task used one seed and one split, and only the MLP was checked across seeds, so differences below about 10% between models should not be over-interpreted. The Gaussian intervals do not represent the heavy-tailed errors; conformal or quantile-based intervals are a natural extension. Finally, the CFD cost was taken from the AirfRANS paper rather than measured and does not include meshing.

The pipeline presented here, from data extraction and physics priors to uncertainty calibration, WSS-based failure analysis and cost accounting, is not specific to airfoils and can be applied to other surrogate modeling problems where CFD data is expensive and extrapolation is required.

## Reproducibility

Code, configurations and result tables are available in this repository. The [README](README.md) lists the commands in order. All training runs are logged to a local MLflow store, and all model choices are recorded in `configs/`.

**Reference.** F. Bonnet, J. A. Mazari, P. Cinnella, P. Gallinari. *AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier–Stokes Solutions.* NeurIPS 2022 Datasets and Benchmarks Track.
