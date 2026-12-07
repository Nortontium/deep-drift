# First look at the environment

A car with Gym-Khana's single-track drift model (Pacejka tyres, separate front and rear wheel speeds) drives the Spielberg track. A simple pure-pursuit controller follows the raceline. There is no RL here yet: the point is to see what the environment looks like and how the car behaves when grip or drivetrain change.

## Setup

Gym-Khana needs **Python 3.10–3.12** (3.13+ does not work). From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If `python3.12` is not on your path, use any 3.10–3.12 interpreter (for example via `pyenv` or `uv`).

> **Note:** `venv` refuses paths that contain a `:`. If your folder is called something like `WISE_26:27`, create the venv somewhere else, e.g. `python3.12 -m venv ~/.venvs/deep-drift`.

## Run

```bash
cd demo
python demo.py                                  # RWD, normal grip, raceline speed
python demo.py --grip 0.6 --speed 1.3           # less grip, 30% faster
python demo.py --drive fwd --grip 0.6 --speed 1.3
python demo.py --grip 0.5 --speed 1.5           # lots of spins
python demo.py --no-render --seconds 40         # console output only
```

A window opens (PyQt6). Click the middle mouse button for the whole-track view and the left button to follow the car again. Press `S` to pause or resume drawing.

| Option | Meaning |
|---|---|
| `--drive rwd/awd/fwd` | Which axle the engine drives (`T_se` = 0 / 0.5 / 1) |
| `--grip` | Scales the tyres' peak friction (1.0 = default) |
| `--speed` | Multiplies the raceline target speed |
| `--accel` | Controller's max acceleration/braking in m/s² (default 3) |
| `--seconds` | Run length |
| `--no-render` | Console output only, no window |
| `--save-frame out.png` | Run headless and save one frame as an image |

## What to look for

Results from 40 s runs on a MacBook:

| Setting | Crashes | Max slip angle |
|---|---|---|
| default (RWD, grip 1.0) | 2 | 256° (one spin) |
| `--grip 0.6 --speed 1.3` | 8 | 10° |
| `--drive fwd --grip 0.6 --speed 1.3` | 11 | 0.2° (pushes straight into the wall) |
| `--grip 0.5 --speed 1.5` | 39 | 158° (spins) |

The controller knows nothing about sliding. A spinning RWD car and an FWD car pushing wide are the behaviours an RL agent would have to learn to handle.

## Notes

- The car is a 1:10-scale model (`f1tenth_std_drift_bias_params`, the package author's preset tuned for oversteer), to match the 1:10-scale tracks.
- Episodes start at 3 m/s, because the model barely pulls away from standstill.
- The reward printed in the console is Gym-Khana's built-in one: progress along the track × 5, and −50 for leaving the track.
- This is not the rally setup yet: the track is asphalt-like, and the tyres are the default ones. See [`docs/CONTEXT.md`](../docs/CONTEXT.md) for the plan.
