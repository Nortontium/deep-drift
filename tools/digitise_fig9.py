"""Trace Tavernini et al. 2013, Fig. 9 (RWD on gravel, green) every 1 m.

Needs the paper PDF (copyrighted, kept locally in ../papers/, not in git)
and pdftoppm. Renders page 14 at 500 dpi into papers/renders/ (ignored)
and writes src/reference/tavernini_gravel_rwd_1m.csv.

    python tools/digitise_fig9.py [path/to/Tavernini2013.pdf]

Per pixel column the curve is the median row of its green pixels. Where
green is hidden under the orange (AWD) curve, which is drawn on top, the
orange stroke's median is used; the two curves coincide there. Columns
with neither are interpolated. Calibration: the x axis on its gridlines
(20, 40, 60, 80 m), each y axis on its gridlines, located in a strip
right of the curves (s = 92-99 m) where only gridlines are drawn; the
V axis also on its frame (0 and 100 km/h). Check against the paper's
text: 55 km/h at the start (Table 3), 44 km/h at the exit (Table 4).
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT.parent / "papers" / "Tavernini2013_MinimumTimeCornering_VSD.pdf"
RENDER = ROOT / "papers" / "renders" / "p-14.png"
OUT = ROOT / "src" / "reference" / "tavernini_gravel_rwd_1m.csv"

# panel: (first row, last row) inside the frame, gridline values
PANELS = {"v_kmh": ((529, 783), (50,)),
          "delta_deg": ((887, 1138), (20, 0, -20)),
          "beta_deg": ((1242, 1497), (60, 40, 20, 0))}
FRAME_COLS = (702, 1733)          # inside the left and right frame
GRID_STRIP = (1665, 1728)         # s ≈ 92-99 m: gridlines only
S_END = 91.0                      # curves end at the finish, 60 + 10π m


def render(pdf):
    RENDER.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pdftoppm", "-r", "500", "-f", "14", "-l", "14", "-png",
                    str(pdf), str(RENDER.with_name("p"))], check=True)


def masks(img):
    r, g, b = (img[..., i] for i in range(3))
    green = (g > r + 50) & (g > b + 40)
    orange = (r > 200) & (g > 80) & (g < 180) & (b < 80)
    dark = img.max(axis=2) < 110
    return green, orange, dark


def runs(idx):
    """Centres of consecutive runs of indices."""
    if len(idx) == 0:
        return []
    splits = np.where(np.diff(idx) > 1)[0] + 1
    return [float(np.mean(p)) for p in np.split(idx, splits)]


def x_calibration(dark):
    """Pixel column -> s [m] from the four vertical gridlines."""
    top, bot = PANELS["v_kmh"][0]
    counts = dark[top + 10:bot - 10, FRAME_COLS[0] + 5:FRAME_COLS[1] - 5].sum(0)
    cols = runs(np.where(counts > 15)[0] + FRAME_COLS[0] + 5)
    assert len(cols) == 4, cols
    k, c = np.polyfit(cols, [20, 40, 60, 80], 1)
    return lambda px: k * px + c


def y_calibration(dark, name, rows, values):
    top, bot = rows
    counts = dark[top:bot, GRID_STRIP[0]:GRID_STRIP[1]].sum(1)
    grid = runs(np.where(counts > 5)[0] + top)
    if name == "v_kmh":
        # V axis runs 0-100 frame to frame: fit on both frames and the
        # 50 gridline (the 100 and 0 lines are the frame itself)
        frame = runs(np.where(dark[top - 8:bot + 8, GRID_STRIP[0]:
                                   GRID_STRIP[1]].sum(1) > 50)[0] + top - 8)
        grid = [frame[0], *grid, frame[-1]]
        values = (100, 50, 0)
    assert len(grid) == len(values), grid
    k, c = np.polyfit(grid, values, 1)
    return lambda py: k * py + c


def trace(green, orange, rows, cols):
    top, bot = rows
    ys = np.full(len(cols), np.nan)
    for i, col in enumerate(cols):
        g = np.where(green[top:bot, col])[0]
        o = np.where(orange[top:bot, col])[0]
        if len(g) >= 3:
            ys[i] = np.median(g) + top
        elif len(o) >= 3:
            ys[i] = np.median(o) + top
    ok = ~np.isnan(ys)
    return np.interp(cols, cols[ok], ys[ok]), ok


def main(pdf=PDF):
    if not RENDER.exists():
        render(pdf)
    img = np.asarray(Image.open(RENDER).convert("RGB")).astype(int)
    green, orange, dark = masks(img)
    to_s = x_calibration(dark)
    cols = np.arange(*FRAME_COLS)
    s_px = to_s(cols)
    keep = s_px <= S_END + 0.3
    cols, s_px = cols[keep], s_px[keep]
    s = np.arange(0.0, S_END + 0.5, 1.0)
    out = {"s_m": s}
    for name, (rows, values) in PANELS.items():
        ys, ok = trace(green, orange, rows, cols)
        to_y = y_calibration(dark, name, rows, values)
        y = to_y(ys)
        # median over ±0.5 m around each metre: smooths the stroke's
        # anti-aliasing without blurring the curve's shape
        out[name] = np.array([np.median(y[np.abs(s_px - si) <= 0.5])
                              for si in s])
        print(f"{name}: traced {ok.mean():.0%} of columns directly")
    header = (
        "# Tavernini et al. 2013, Fig. 9: RWD (green) on gravel (tyre 4), "
        "180 deg hairpin R10 m.\n"
        "# Traced every 1 m by tools/digitise_fig9.py at 500 dpi, "
        "calibrated on the gridlines and the V frame (about +-1 km/h, +-1 deg; reads 55.9 km/h at the start and 45.0 at the exit, paper 55 and 44); where "
        "orange (AWD) hides green, its stroke is used.\n"
        "# Paper signs: beta > 0 = drift, delta < 0 = steering into the "
        "(left) turn.\n"
        "s_m,v_kmh,beta_deg,delta_deg\n")
    rows = "".join(f"{a:.0f},{b:.1f},{c:.1f},{d:.1f}\n" for a, b, c, d in
                   zip(s, out["v_kmh"], out["beta_deg"], out["delta_deg"]))
    OUT.write_text(header + rows)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
