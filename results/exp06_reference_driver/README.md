# exp06: hand-written driver following Tavernini's manoeuvre (no RL)

**Question:** does the paper's fastest manoeuvre (Fig. 9, RWD on gravel) exist in our simulator? A success would prove it; a failure only says this driver can't do it.

**Setup:** paper's hairpin. The driver looks up the target speed, slip and steering at its position on the track and corrects: δ = δ_ref + k_β(β − β_ref) − k_n·n − k_c·χ, throttle k_v(v_ref − v). Sweep over 108 gain settings, at the agent's limits (10 Hz, 1 rad/s). Two targets: the paper's values and the easy line (`easy_reference`: peak slip 30°, slowest ≈ 11 km/h, line 75 % as far inside).

**Result:**

| Target | Finished | Best run |
|---|---|---|
| Paper (54° slip, 14 km/h) | 0/108 | builds the slip like the paper up to s ≈ 35 m but is far too fast (41 instead of 29 km/h at s = 30) and slides off at s ≈ 45 m; braking harder makes it spin |
| Easy line (30°, ≈ 11 km/h) | 12/108 | **finished in 13.87 s**, drifting up to 53°, but wide near the outer edge instead of on the line |

So a drift through this corner is drivable in our simulator. Holding the line during the drift needs throttle and steering coordinated, which this driver doesn't do.

**Files:** `figures/best_run.png`, `figures/best_run_easy.png`; `gifs/exp06_driver_paper_line_off_at_45m.gif`, `gifs/exp06_driver_paper_line_brakes_harder_spins.gif`, `gifs/exp06_driver_easy_line_13.9s.gif`. Run: `python -m experiments.exp06_reference_driver.run [--reference easy]`.
