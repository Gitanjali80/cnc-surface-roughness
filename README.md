# cnc-surface-roughness

**Physics-informed ML for predicting turned-surface roughness (Ra), with calibrated
prediction intervals and a feed/speed optimizer that maximises material removal rate
under a roughness spec.**

The textbook formula `Ra ≈ f² / (32·r)` (feed `f`, nose radius `r`) is off by 60%+ on real
parts, because it ignores built-up edge, tool wear, the minimum-chip-thickness floor and chatter.
Pure ML needs lots of expensive test cuts. This project combines both: the kinematic Ra and a
slenderness (chatter) index are fed to a gradient-boosting model as features. That beats pure ML
when only a few hundred cuts are available, which is the usual situation in a shop.

The answer comes with a **split-conformal 90% prediction interval**. The optimizer uses the
*upper* bound, so the parameters it recommends meet the drawing spec with stated confidence and
not just on average.

## Quick start

```bash
pip install -r requirements.txt
python -m roughml train                                  # synthetic data, saves roughness_model.joblib
python -m roughml predict --vc 200 --feed 0.15 --ap 1.0 --material steel_1045 --nose-radius 0.8
python -m roughml optimize --ra-max 1.6 --material steel_1045 --nose-radius 0.8 --wear 0.1 --overhang 3
```

### Train on your own measurements

```bash
python -m roughml train --csv my_cuts.csv
```

CSV columns:

| column | unit | notes |
|---|---|---|
| `cutting_speed` | m/min | Vc |
| `feed` | mm/rev | f |
| `depth_of_cut` | mm | ap |
| `nose_radius` | mm | insert rε |
| `flank_wear` | mm | VB (0 = fresh insert) |
| `overhang_ratio` | - | tool/bar overhang L/D |
| `coolant` | 0/1 | flood coolant on |
| `material` | - | `steel_1045`, `stainless_304`, `aluminum_6061` |
| `ra_um` | µm | measured Ra (target) |

`python -m roughml generate --n 500` writes an example file in this format.

## Results (600 training cuts, 1000 test cuts)

```
Textbook f^2/(32r) only : MAPE=66.2%
Pure ML                 : R2(log)=0.944  MAE=3.400 um  MAPE=22.4%  90%-interval coverage=88.1%
Physics-informed ML     : R2(log)=0.965  MAE=3.006 um  MAPE=17.8%  90%-interval coverage=87.9%
```

(The simulated measurements carry about 12% multiplicative scatter, so roughly 10% MAPE is the floor.)

Optimizer, steel 1045, 0.8 mm nose, VB 0.1 mm, spec Ra ≤ 1.6 µm:

```
 cutting_speed  feed  depth_of_cut  ra_pred  ra_hi  mrr_cm3_min
         350.0 0.115         3.000    1.078  1.560      120.750
         337.5 0.115         3.000    1.078  1.560      116.438
```

With a long, slender setup (`--overhang 5`) the optimizer automatically backs feed off to
0.055 mm/rev, because chatter eats the roughness budget.

## The process model behind the synthetic data (`roughml/data.py`)

`Ra = (f²/32r + floor) × BUE(Vc, material, coolant) × wear(VB) × chatter(ap·(L/D)³) × material × scatter`

* **BUE**: Gaussian bump around each material's built-up-edge speed, halved with coolant
* **wear**: `1 + 2.5·VB + 8·VB²`
* **chatter**: logistic onset in `ap·(L/D/4)³`, a stiffness proxy
* **scatter**: lognormal, σ = 0.12

Swap in your own data with `--csv`. The model code doesn't depend on the simulator.

## Tests

```bash
python -m pytest
```

Covers the kinematic formula, accuracy, interval coverage, whether the physics features beat pure ML
on small data, and whether the optimizer respects the spec.

MIT licensed.
