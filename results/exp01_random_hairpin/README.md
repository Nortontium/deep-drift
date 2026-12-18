# exp01: random agent on the hairpin

**Question:** how far does random driving get? Lower bound for every other agent.

**Setup:** hairpin as in Tavernini et al. 2013 (30 m straights, R 10 m, 10 m road, gravel, RWD, 55 km/h start), 50 episodes of uniformly random steering and throttle/brake.

**Result:** 0 of 50 finish. Random steering averages out, so the car goes straight on and leaves the track at the start of the curve after ≈ 2–2.5 s (max slip 112°).

**Files:** `figures/trajectories.png` (all 50 paths, slip over time). Run: `python -m experiments.exp01_random_hairpin.run`.
