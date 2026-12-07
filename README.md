# deep-drift
A project trying to get a Deep Reinforcement Learning agent to "reinvent" drifting under optimal conditions.

Reinforcement Learning group project, WiSe 26/27 (Prof. Dr.-Ing. Maike Stern).

**Question:** can an RL agent that is rewarded only for progress learn to drift on a gravel rally track on its own, and get faster by doing it?

- [`docs/CONTEXT.md`](docs/CONTEXT.md): what we found out so far: papers, why rally, the environment (Gym-Khana), the RL setup (SAC) and the plan
- [`docs/LEARNINGS.md`](docs/LEARNINGS.md): bugs, physics insights and baselines found while building
- [`demo/`](demo): a first look at the environment you can run on your own machine

## Structure

| Folder | Content |
|---|---|
| `src/envs/` | Reusable environment code (tracks, tyres, `make_env`) |
| `src/agents/` | Agents (random, later SAC) |
| `experiments/expNN_name/` | One `run.py` per experiment, wires env + agent |
| `results/expNN_name/figures/` | Figures of that experiment (keep few) |

Run an experiment from the repo root: `python -m experiments.exp01_random_hairpin.run`

## Quick start

Needs Python 3.10–3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd demo && python demo.py
```
