# Physics-informed prediction of EV ladder-frame responses

## 1. Engineering problem

This study tests whether a model trained on beam finite element results can screen new EV ladder-frame geometries quickly enough to help with minimum-mass design. It predicts vertical bending deflection, nominal bending stress, torsional stiffness, and nominal stress under torsion. The study compares regressors with a hybrid that calculates bending analytically and learns the two torsion responses. A final optimization compares the hybrid with direct PyNite and checks both proposed frames in PyNite.

## 2. Dataset and engineering assumptions

The course dataset contains 10,000 designs, evenly divided between aluminum and steel, with two completed PyNite cases per design. Latin hypercube sampling varied wheelbase, outside frame width, and the width, height, and wall thickness of the two rectangular tube sections. Both cases use the same stepped five-crossmember ladder. The bending fixture applies the published regional load resultants. The learning dataset applies a 5,000 N·m roll torque in torsion. The original paper comparison uses the paper's opposing 11,246 N forces instead.

The material importer retains source identifiers and normalizes units. The admitted aluminum entries share their elastic constants and density, while their yield strengths vary. The steel entries span multiple elastic property combinations. The inputs for structural response prediction are the dimensions and elastic properties. The yield strength is used separately when classifying a design under the screening limits. The [EDA notebook](../notebooks/dataset_eda.ipynb) shows response distributions, geometry coverage, and the effect of changing a screening threshold.

The reference comparison produced 1.215 mm of peak total nodal bending displacement. The paper reports about 0.19 mm from the Fusion contour. Our nominal geometry gives 21.993 mm in the matched-force torsion fixture, while the published contour gives 9.991 mm. The paper leaves details of supports and load patches uncertain. In the earlier sensitivity exercise, clamping axle rotations brought the beam bending displacement to 0.196 mm. Under the default paper-comparison assumptions, the modeled masses of the 4130 and A36 variants are 261.1 kg and 322.5 kg, compared with 344 kg and 470 kg reported in Table 7. These discrepancies define the limit of the paper comparison. The learning targets and design verification refer to the documented beam model and its fixtures. [Paper, §§3 and 6](https://doi.org/10.1088/1742-6596/2601/1/012014) · [Reference simulation notes](reference-simulations.md)

## 3. Models and evaluation

The main experiment held complete geometry groups together and reserved 7,000 designs for development, 1,500 for calibration, and 1,500 for final test. Three-fold grouped cross-validation within development selected parameters by mean absolute error. A second experiment held out material grades and used 1,520 test designs. Its results address transfer to catalog grades absent from development, with the elastic-property coverage caveat above.

The trained comparisons were a median predictor, log-space Ridge, Extra Trees, and physics-informed Ridge. Physics-informed Ridge adds cross-section moments and a torsion constant derived from the tube dimensions. It fits log responses after removing an approximate physical scale and restores the original units at prediction. The hybrid uses a one-rail equilibrium and virtual-work calculation for bending and uses the physics-informed predictions for torsion. Under the symmetric bending load and supports, both rails move together. The maximum discrepancies against the 10,000 stored PyNite bending cases were about 1.4 × 10⁻¹¹ mm for deflection and 5.2 × 10⁻¹¹ MPa for stress.

For illustrative screening, a design must stay below 3 mm bending deflection, meet a minimum 5,000 N·m/deg torsional stiffness, and retain a yield factor of at least two for both nominal stresses. The calibration split sets an empirical prediction margin. A prediction whose range crosses a limit is deferred to PyNite.

## 4. Results and engineering interpretation

### Held-out geometry test

| Model | Deflection MAE (mm) | Bending stress MAE (MPa) | Torsional stiffness MAE (N·m/deg) | Torsion stress MAE (MPa) |
| --- | ---: | ---: | ---: | ---: |
| Median | 2.162 | 17.307 | 7,904.6 | 18.582 |
| Log Ridge | 0.086 | 0.670 | 682.4 | 6.509 |
| Extra Trees | 0.160 | 1.028 | 1,384.8 | 3.665 |
| Physics-informed Ridge | 0.015 | 0.00015 | 39.9 | 2.701 |
| Exact bending and learned torsion | ≈0 | ≈0 | 39.9 | 2.701 |

The development learning curve illustrates diminishing returns for the global torsion stress output. Physics-informed Ridge improved from 6.42 MPa with 250 training designs to 2.76 MPa with 2,000, then to 2.63 MPa with the full 4,666-design training portion of that validation fold. The earlier pilot used separate governing-member stress labels to improve on an aggregate-stress target. A future experiment can test that method on this distribution.

![Validation errors as the training set grows](../notebooks/figures/course-learning-curves.png)

Without a screening margin, the all-ML model made two false passes and seven false fails, while the hybrid made two false passes and five false fails. After applying the calibration margin, both had zero incorrect accepted or rejected decisions on this test, and each deferred 75 designs. Both deferred 56 of the 60 designs nearest the limits. This is the observed trade-off for this test population and these limits.

![Screening decisions on held-out geometries and near the design limit](../notebooks/figures/course-screening.png)

### Timing and design search

The warm timing experiment evaluated the same held-out designs using the same four outputs. The median single-design time was 40.60 ms for PyNite and 2.03 ms for the hybrid. In batches of 24 the times were 37.50 and 0.125 ms per design. These times exclude reading and loading the saved model. Dataset generation, training, and extra solver checks near the limits are separate costs.

The two constrained searches used the same Alclad 2014-T3 catalog material, 2.45 m wheelbase, 1.52 m width, six normalized tube variables, starting points, and cap of 220 response evaluations. The hybrid used its calibrated margin during search. Both lightest feasible candidates found by the searches passed a fresh PyNite solve.

| Search evaluator | Response evaluations | Search time (s) | Verified mass (kg) | Verified torsional stiffness (N·m/deg) |
| --- | ---: | ---: | ---: | ---: |
| Direct PyNite | 220 | 7.80 | 50.57 | 5,000.50 |
| Exact bending and learned torsion | 136 | 0.36 | 51.46 | 5,260.27 |

The hybrid found a frame about 1.8% heavier with more stiffness margin. The times include each search and exclude the final verification solve, which took about 0.03 s for each candidate. The comparison measures the best designs found under the stated starting points and budget. [Timing experiment](../notebooks/model_evaluation.ipynb) · [Design search and verification](../notebooks/chassis_optimization.ipynb)

![Batched evaluation times and verified candidate masses](../notebooks/figures/course-engineering.png)

## 5. Conclusions

Physics-informed features improved all four errors on the geometry test relative to the raw Ridge and Extra Trees baselines. The exact bending solution removed the need to approximate bending for the fixed symmetric fixture. Learned torsion enabled much faster batch screening, but the concentration of deferrals near the boundary and the difference between predicted and verified optimization margins justify using PyNite for shortlisted designs.

The most promising accuracy extension is to recover member-level nominal torsion stresses for designs near governing-member switches and test whether the separate stress predictions improve the global peak. For a physical validation claim, the next evidence would be a matched fixture and shell, solid, or measured chassis results with documented supports, loads, and measurement points.
