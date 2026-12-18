# GIF gallery

Runs on the hairpin as in Tavernini et al. 2013 (30 m straights, 10 m road, gravel, RWD, 55 km/h start). Each GIF shows the car (purple), the target line (green dashed), a green dot where the target car is at the same moment, and live speed and slip-angle curves over the track next to the target's. Newest first.

| GIF | What it shows | Result |
|---|---|---|
| [exp07_speedrun_75k_off_at_45m.gif](exp07_speedrun_75k_off_at_45m.gif) | SAC (Cai) with Cai's uncapped speed reward, easy line, 75k steps | drifts like the target up to s = 35 m but barely brakes (47 instead of 15 km/h at s = 40), off at s = 45 m |
| [../exp07_cai_reference/easy/figures/run_seed0.gif](../exp07_cai_reference/easy/figures/run_seed0.gif) | **SAC run 2** (Cai, capped speed reward, spin limit), easy line, final model (300k) | **finished in 10.35 s, clean drift (22–34° slip), line error 0.26 m** |
| [exp07_run2_100k_drift_10.4s.gif](exp07_run2_100k_drift_10.4s.gif) | SAC run 2 after 100k steps | finished in 10.35 s, same drift, line error 0.40 m |
| [../exp07_cai_reference/easy_run1_no_spin_limit/figures/run_seed0.gif](../exp07_cai_reference/easy_run1_no_spin_limit/figures/run_seed0.gif) | SAC run 1 (no spin limit), easy line, final model (300k) | finished in 11.7 s with a 360° spin at the apex |
| [exp07_run1_50k_pirouette.gif](exp07_run1_50k_pirouette.gif) | SAC run 1 after 50k steps, when the pirouette first appears | finished in 12.6 s, spin at s ≈ 48 m |
| [exp06_driver_easy_line_13.9s.gif](exp06_driver_easy_line_13.9s.gif) | Hand-written driver (exp06) on the easy line | finished in 13.87 s, drifts (up to 53°) but wide, near the outer edge |
| [exp06_driver_paper_line_brakes_harder_spins.gif](exp06_driver_paper_line_brakes_harder_spins.gif) | Hand-written driver on the paper's line, braking harder | spins at the apex, off after 9.3 s |
| [exp06_driver_paper_line_off_at_45m.gif](exp06_driver_paper_line_off_at_45m.gif) | Hand-written driver on the paper's line, best of 108 settings | far too fast (41 instead of 29 km/h at s = 30), slides off at s ≈ 45 m |
| [exp02_rule_based_18.1s.gif](exp02_rule_based_18.1s.gif) | Rule-based baseline (exp02, a_lat 2.0), target = paper's line | finished in 18.11 s, mostly grip, slides on the exit |

Make a GIF of any run with `src/animate.py` (`record_run`, then `animate_run`); `experiments/exp07_cai_reference/evaluate.py` writes one for each final model.
