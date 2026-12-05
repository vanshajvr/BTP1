"""Phase 3 report: frozen PID versions beside the open-loop references, on test, OOD and (once every
PID version is frozen) the locked held-out scenario. Three sensor-noise seeds per scenario.

Writes results/phase3_pid.md, figures/phase3_pid.png, and appends to docs/heldout_log.md every time the
held-out scenario is run (that file is committed, so the history shows when held-out data was first used).
Never re-tune after reading this.
"""
from pathlib import Path
import datetime as dt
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
from controllers.pid import CONFIG_DIR, VERSIONS, CDUPID  # noqa: E402
from sim import scenarios as S  # noqa: E402
from sim.run_sim import simulate  # noqa: E402

SEEDS = (0, 1, 2)
COLORS = {"pid_v2": "#2a78d6", "pid_v1": "#e07b39", "open_loop_lean": "#6f6f68", "max_cooling": "#c9c9c2"}
RED = "#c0392b"


def main():
    frozen = [v for v in VERSIONS if (CONFIG_DIR / f"pid_{v}.json").exists()]
    run_heldout = set(frozen) == set(VERSIONS)
    scen = S.test_set() + S.ood_set() + (S.heldout_set() if run_heldout else [])
    ctrls = {f"pid_{v}": (lambda v=v: CDUPID(version=v)) for v in frozen}
    ctrls.update({"open_loop_lean": LeanConstant, "open_loop_nominal": Constant, "max_cooling": MaxCooling})

    rows, keep = [], {}
    for sc in scen:
        for name, make in ctrls.items():
            ms = []
            for seed in SEEDS:
                lg = simulate(make(), sc, seed=seed, allow_heldout=sc.split == "heldout")
                ms.append(compute(lg))
                if seed == 0:
                    keep[sc.name, name] = lg
            Js = [episode_cost(m) for m in ms]
            rows.append(dict(scenario=sc.name, split=sc.split, controller=name,
                             J=np.mean(Js), J_min=min(Js), J_max=max(Js),
                             peak_T=max(m["peak_T"] for m in ms), mean_T=np.mean([m["mean_T"] for m in ms]),
                             Ks_above=np.mean([m["Ks_above"] for m in ms]),
                             E_pump=np.mean([m["E_pump_kWh"] + m["E_fw_pump_kWh"] for m in ms]),
                             travel=np.mean([m["travel_pump"] + m["travel_primary"] + m["travel_racks"] for m in ms]),
                             ms_p95=max(m["compute_ms_p95"] for m in ms)))
    if run_heldout:
        with open(ROOT / "docs" / "heldout_log.md", "a") as f:
            for h in S.heldout_set():
                f.write(f"- {dt.datetime.now().isoformat(timespec='seconds')}: `{h.name}` run with "
                        f"{', '.join(ctrls)} (seeds {SEEDS}), fingerprint {S.scenario_fingerprint(h)[:16]}...\n")

    head = ["scenario", "split", "controller", "J (mean)", "J range", "peak T (C)", "mean T (C)", "K s above",
            "pumping kWh", "travel", "p95 ms"]
    md = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for r in rows:
        md.append(f"| {r['scenario']} | {r['split']} | {r['controller']} | {r['J']:.3f} | {r['J_min']:.3f}-"
                  f"{r['J_max']:.3f} | {r['peak_T']:.1f} | {r['mean_T']:.1f} | {r['Ks_above']:.1f} | "
                  f"{r['E_pump']:.3f} | {r['travel']:.1f} | {r['ms_p95']:.3f} |")
    lines = []
    for n in ctrls:
        mine = [r for r in rows if r["controller"] == n]
        lines.append(f"- `{n}`: J summed over the 8 test scenarios {sum(r['J'] for r in mine if r['split'] == 'test'):.2f}; "
                     f"scenarios with any overshoot {sum(r['Ks_above'] > 0 for r in mine)} of {len(scen)}; "
                     f"median pumping {np.median([r['E_pump'] for r in mine]):.3f} kWh per 30 min")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "phase3_pid.md").write_text(
        "# Phase 3: frozen PID versions on test, OOD and held-out (3 noise seeds)\n\nPlaceholder plant parameters. "
        "J = shared cost (analysis/cost.py). Peak T is the worst seed; other columns are seed means. "
        "PID v2 was designed after PID v1 failed the stuck-valve test (decision D7).\n\n"
        + "\n".join(lines) + "\n\n" + "\n".join(md) + "\n")

    n = len(scen)
    cols = 3
    fig, ax = plt.subplots(-(-n // cols), cols, figsize=(15, 3.1 * -(-n // cols)), sharex=True, sharey=True)
    for a in ax.flat[n:]:
        a.axis("off")
    order = [c for c in ("max_cooling", "open_loop_lean", "pid_v1", "pid_v2") if c in ctrls]
    for a, sc in zip(ax.flat, scen):
        for name in order:
            lg = keep[sc.name, name]
            a.plot(lg["t"], lg["T_gpu"].max(axis=1), color=COLORS[name], lw=1.6 if name.startswith("pid") else 1.0,
                   label=name)
        for e in sc.events:
            a.axvline(e.t, color=RED, lw=0.8, ls=":")
        a.axhline(85, color=RED, lw=1, ls="--")
        js = ", ".join(f"{c.replace('open_loop_', '')} {next(r['J'] for r in rows if r['scenario'] == sc.name and r['controller'] == c):.2f}"
                       for c in order if c != "max_cooling")
        a.set_title(f"{sc.name}  J: {js}", fontsize=8.5, loc="left")
        a.set_ylim(40, 120)
        a.grid(alpha=0.25)
    ax.flat[0].legend(frameon=False, fontsize=8, loc="lower right")
    for a in ax[:, 0]:
        a.set_ylabel("Hottest GPU lump (C)")
    for a in ax[-1]:
        a.set_xlabel("Time (s)")
    fig.suptitle("Phase 3: PID v1 (orange) and v2 (blue) against open-loop references. Red dashed = 85 C limit, "
                 "red dotted = fault", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase3_pid.png", dpi=100)
    print("\n".join(lines))
    print("\n".join(md))


if __name__ == "__main__":
    main()
