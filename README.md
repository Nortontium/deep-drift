# deep-drift
A project trying to get a Deep Reinforcement Learning agent to "reinvent" drifting under optimal conditions.

Reinforcement Learning group project, WiSe 26/27 (Prof. Dr.-Ing. Maike Stern).

**Question:** can an RL agent that is rewarded only for progress learn to drift on a gravel rally track on its own, and get faster by doing it?

- [`docs/CONTEXT.md`](docs/CONTEXT.md): what we found out so far: papers, why rally, the environment (Gym-Khana), the RL setup (SAC) and the plan
- [`docs/LEARNINGS.md`](docs/LEARNINGS.md): bugs, physics insights and baselines found while building
- [`demo/`](demo): a first look at the environment you can run on your own machine

## Structure

| Path | Content |
|---|---|
| `src/envs/vehicle.py` | Tavernini's car and tyre curves (4 surfaces, RWD/AWD/FWD) |
| `src/envs/hairpin/` | 10 m gravel hairpin: track, env wrapper, `make_env()` |
| `src/agents/` | Random agent, simple rule-based agent (later SAC) |
| `src/rollout.py` | Agent evaluation (not training): plays episodes with any agent (`act(obs)`) and records the same data, so all agents are compared the same way |
| `src/plotting.py` | Same figure for every experiment: trajectories and slip angle |
| `experiments/expNN_name/` | One `run.py` per experiment, wires env + agent |
| `results/expNN_name/figures/` | Figures of that experiment (keep few) |

| Experiment | What |
|---|---|
| `exp01_random_hairpin` | Random agent (baseline) |
| `exp02_simple_hairpin` | Rule-based agent, sweep over cornering speed (12.83 s best) |

## Quick start

Needs Python 3.10–3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Experiments run from the repo root:

```bash
python -m experiments.exp02_simple_hairpin.run
```

The Gym-Khana demo runs from its folder: `cd demo && python demo.py`.
