"""Phase 1 gate plot: open-loop step responses from the nominal point.

Usage: python scripts/phase1_step_responses.py   ->  figures/phase1_step_responses.png
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plant import NOMINAL_POS, NOMINAL_Q, NOMINAL_TFW, Plant  # noqa: E402

T_END, T_STEP = 600, 60
CASES = [  # (title, which input, index, new value)
    ("Rack 1 load 100 to 120 kW", "Q", 0, 120.0),
    ("Pump speed 0.70 to 0.80", "cmd", 0, 0.80),
    ("Primary valve 0.82 to 0.72", "cmd", 1, 0.72),
    ("Rack 1 valve 0.70 to 0.40", "cmd", 2, 0.40),
]


def run(kind, idx, val):
    pl = Plant()
    pl.reset(NOMINAL_POS, NOMINAL_Q, NOMINAL_TFW)
    t, tj, tsup, m1, pp = [], [], [], [], []
    for k in range(T_END):
        cmd, q = list(NOMINAL_POS), list(NOMINAL_Q)
        if k >= T_STEP:
            (q if kind == "Q" else cmd)[idx] = val
        pl.step(cmd, q, NOMINAL_TFW)
        d = pl.diagnostics()
        t.append(pl.t)
        tj.append(d["T_gpu"].copy())
        tsup.append(d["T_cdu_sup"])
        m1.append(d["m_rack"][0])
        pp.append(d["P_pump"])
    return np.array(t), np.array(tj), np.array(tsup), np.array(m1), np.array(pp)


def main():
    blue, grey = "#2a78d6", "#9a9a92"
    fig, ax = plt.subplots(3, 4, figsize=(15, 8.5), sharex=True)
    for c, (title, kind, idx, val) in enumerate(CASES):
        t, tj, tsup, m1, pp = run(kind, idx, val)
        a = ax[0, c]
        a.plot(t, tj[:, 1:].mean(1), color=grey, lw=1.8, label="Racks 2-4 (mean)")
        a.plot(t, tj[:, 0], color=blue, lw=1.8, label="Rack 1")
        a.set_title(title, fontsize=11, loc="left")
        a = ax[1, c]
        a.plot(t, tsup, color=blue, lw=1.8)
        a.axvline(T_STEP + 24, color=grey, ls=":", lw=1)   # nominal round trip; longer at lower flow (D5)
        a = ax[2, c]
        a.plot(t, m1, color=blue, lw=1.8, label="Rack 1 flow")
        a2 = a.twinx()
        a2.plot(t, pp, color=grey, lw=1.4, ls="--", label="Pump power")
        a2.set_ylim(0, max(3.0, pp.max() * 1.3))
        if c == 3:
            a2.set_ylabel("Pump power (kW), dashed")
        for r in range(3):
            ax[r, c].axvline(T_STEP, color="k", lw=0.6, alpha=0.4)
            ax[r, c].grid(alpha=0.25)
    ax[0, 0].set_ylabel("GPU temperature (C)")
    ax[1, 0].set_ylabel("CDU supply temp (C)")
    ax[2, 0].set_ylabel("Rack 1 flow (kg/s)")
    for c in range(4):
        ax[2, c].set_xlabel("Time (s)")
    ax[0, 0].legend(frameon=False, fontsize=9)
    ax[1, 0].text(T_STEP + 26, ax[1, 0].get_ylim()[0], " step + 24 s (nominal round trip)", fontsize=8, color=grey, va="bottom")
    fig.suptitle("Phase 1: open-loop step responses from nominal (PG25, flow-dependent pipes, placeholder parameters, dt = 1 s)",
                 fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    out = Path(__file__).resolve().parents[1] / "figures" / "phase1_step_responses.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
