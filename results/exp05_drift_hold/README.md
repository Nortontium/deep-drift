# exp05: SAC starting already in a drift (Hannes)

**Question:** once in a drift, can SAC learn to hold it?

**Setup:** as exp03 v2, but every episode starts drifting (β −30…−20°, 5–7 m/s) and the crash penalty is −10 instead of −50. 300k steps. Car values before the paper match.

**Result:** from 50k steps on every checkpoint holds the drift for the full 20 s (5/5 evaluation episodes); 100 % full episodes in training from ≈ 250k. β ≈ −24° ± 1° at 5.7 m/s, but without counter-steer (δ ≈ +3°, front and rear both sliding). Confirms exp03 was an exploration problem; starting the drift from a normal start stays open.

**Files:** `figures/training_seed0.png`, `figures/checkpoints_seed0.png`, `figures/sac_internals_seed0.png`, `figures/eval_seed0.png`.
