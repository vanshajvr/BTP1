"""Phase 3 report: the FROZEN PID (configs/pid.json) on the test and OOD scenarios, beside the open-loop
references. Three sensor-noise seeds per scenario. Writes results/phase3_pid.md and figures/phase3_pid.png.
Run only after the config is frozen; never re-tune after reading this.
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.cost import episode_cost  # noqa: E402
from analysis.metrics import compute  # noqa: E402
from controllers.baselines import Constant, LeanConstant, MaxCooling  # noqa: E402
from controllers.pid import CDUPID  # noqa: E402
from sim import scenarios as S  # noqa: E402
from sim.run_sim import simulate  # noqa: E402

SEEDS = (0, 1, 2)
BLUE, GREY, LIGHT, RED = "#2a78d6", "#6f6f68", "#b9b9b1", "#c0392b"


def main():
    scen = S.test_set() + S.ood_set()
    ctrls = {"pid": CDUPID, "open_loop_lean": LeanConstant, "open_loop_nominal": Constant, "max_cooling": MaxCooling}
    rows, keep = [], {}
    for sc in scen:
        for name, C in ctrls.items():
            ms = []
            for seed in SEEDS:
                lg = simulate(C(), sc, seed=seed)
                ms.append(compute(lg))
                if seed == 0:
                    keep[sc.name, name] = lg
            rows.append(dict(
                scenario=sc.name, split=sc.split, controller=name,
                J=np.mean([episode_cost(m) for m in ms]), J_min=min(episode_cost(m) for m in ms),
                J_max=max(episode_cost(m) for m in ms),
                peak_T=max(m["peak_T"] for m in ms), mean_T=np.mean([m["mean_T"] for m in ms]),
                Ks_above=np.mean([m["Ks_above"] for m in ms]),
                E_pump=np.mean([m["E_pump_kWh"] + m["E_fw_pump_kWh"] for m in ms]),
                travel=np.mean([m["travel_pump"] + m["travel_primary"] + m["travel_racks"] for m in ms]),
                ms_p95=max(m["compute_ms_p95"] for m in ms)))
    head = ["scenario", "controller", "J (mean)", "J range", "peak T (C)", "mean T (C)", "K s above",
            "pumping kWh", "travel", "p95 ms"]
    md = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for r in rows:
        md.append(f"| {r['scenario']} | {r['controller']} | {r['J']:.3f} | {r['J_min']:.3f}-{r['J_max']:.3f} | "
                  f"{r['peak_T']:.1f} | {r['mean_T']:.1f} | {r['Ks_above']:.1f} | {r['E_pump']:.3f} | "
                  f"{r['travel']:.1f} | {r['ms_p95']:.3f} |")
    tot = {n: sum(r["J"] for r in rows if r["controller"] == n and r["split"] == "test") for n in ctrls}
    viol = {n: sum(r["Ks_above"] > 0 for r in rows if r["controller"] == n) for n in ctrls}
    summary = "\n".join(f"- `{n}`: total J over the 8 test scenarios {tot[n]:.2f}; scenarios with any overshoot "
                        f"{viol[n]} of {len(scen)}" for n in ctrls)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "phase3_pid.md").write_text(
        "# Phase 3: frozen PID on test + OOD (3 noise seeds)\n\nPlaceholder plant parameters. J = shared cost "
        "(analysis/cost.py): pumping kWh + 0.01 per K s above 85 C + 0.002 per unit travel. "
        "Peak T is the worst seed; other columns are seed means.\n\n" + summary + "\n\n" + "\n".join(md) + "\n")

    fig, ax = plt.subplots(3, 3, figsize=(15, 9), sharex=True, sharey=True)
    for a, sc in zip(ax.flat, scen):
        for name, col, lw in (("max_cooling", LIGHT, 1.0), ("open_loop_lean", GREY, 1.0), ("pid", BLUE, 1.6)):
            lg = keep[sc.name, name]
            a.plot(lg["t"], lg["T_gpu"].max(axis=1), color=col, lw=lw, label=name)
        a.axhline(85, color=RED, lw=1, ls="--")
        j = {n: next(r["J"] for r in rows if r["scenario"] == sc.name and r["controller"] == n)
             for n in ("pid", "open_loop_lean")}
        a.set_title(f"{sc.name}   J: pid {j['pid']:.2f}, lean {j['open_loop_lean']:.2f}", fontsize=9.5, loc="left")
        a.set_ylim(40, 110)
        a.grid(alpha=0.25)
    ax[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    for a in ax[:, 0]:
        a.set_ylabel("Hottest GPU lump (C)")
    for a in ax[-1]:
        a.set_xlabel("Time (s)")
    fig.suptitle("Phase 3: frozen PID (blue) holds the GPUs near its setpoint on lean pumping; red dashed = 85 C limit",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase3_pid.png", dpi=100)
    print(summary)
    print("\n".join(md))


if __name__ == "__main__":
    main()
