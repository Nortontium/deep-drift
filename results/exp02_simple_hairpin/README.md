# exp02: rule-based driver on the hairpin (baseline)

**Question:** how fast does a careful hand-written driver get through the hairpin? The time SAC has to beat.

**Setup:** same hairpin as the paper. The driver follows the centreline's curvature and limits its lateral acceleration a_lat; sweep a_lat = 1.0–3.0 m/s².

**Result:**

| a_lat | Result | Max slip |
|---|---|---|
| 1.0 | 24.26 s | 21° |
| 1.5 | 20.43 s | 26° |
| **2.0** | **18.11 s** | 32° |
| 2.5 / 3.0 | off track | 120° / 308° |

Best 18.11 s (paper optimum: 9.215 s). It drives mostly on grip; the slip comes from wheelspin on the exit (on the 30 m exit straight it goes full throttle at ≈ 3 m/s while still turning). On the earlier 20 m / 8 m track it reached 12.83 s.

**Files:** `figures/trajectories.png`, `gifs/exp02_rule_based_18.1s.gif` (a_lat 2.0, paper's line drawn in). Run: `python -m experiments.exp02_simple_hairpin.run`.
