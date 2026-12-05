"""Phase 4 report: the FROZEN MPC (configs/mpc.json) beside PID v2 and the open-loop references.

- Test, OOD and held-out scenarios, 3 sensor-noise seeds (held-out runs are logged in docs/heldout_log.md).
- Forecast value: perfect vs persistence load forecast on the test set (seed 0). Reported, never tuned on.
- Horizon sweep on the TUNING set (seed 0): Np = 8, 12, 16, 20 decisions with the other settings frozen.
Writes results/phase4_mpc.md and figures/phase4_mpc.png. Never re-tune after reading this.
"""
from pathlib import Path
import datetime as dt
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.cost import episode_cost  # noqa: E402
from analysis.metrics import compute  # noqa: E402
from controllers.baselines import Constant, LeanConstant  # noqa: E402
from controllers.mpc import CONFIG_PATH, MPC  # noqa: E402
from controllers.pid import CDUPID  # noqa: E402
from sim import scenarios as S  # noqa: E402
from sim.run_sim import simulate  # noqa: E402

warnings.filterwarnings("ignore")
SEEDS = (0, 1, 2)
COLORS = {"mpc": "#2a78d6", "pid_v2": "#e07b39", "open_loop_lean": "#6f6f68"}
RED = "#c0392b"
MAKERS = {"mpc": lambda: MPC(), "pid_v2": lambda: CDUPID(version="v2"),
          "open_loop_lean": LeanConstant, "open_loop_nominal": Constant}


def run_one(args):
    name, sc_name, split, seed, forecast, cfg = args
    sc = {s.name: s for s in S.test_set() + S.ood_set() + S.heldout_set() + S.tuning_set()}[sc_name]
    ctrl = MPC(cfg) if cfg is not None else MAKERS[name]()
    lg = simulate(ctrl, sc, seed=seed, forecast=forecast, allow_heldout=split == "heldout")
    m = compute(lg)
    extra = {}
    if isinstance(ctrl, MPC):
        st = np.array(ctrl.solve_times) * 1e3
        extra = dict(solve_p95=float(np.percentile(st, 95)), solve_max=float(st.max()),
                     failures=ctrl.failures, fallbacks=ctrl.fallbacks)
    keep = dict(t=lg["t"], hot=lg["T_gpu"].max(axis=1), P=lg["P_pump"] + lg["P_fw_pump"]) if seed == 0 else None
    return (name, sc_name, split, seed, forecast, m, episode_cost(m), extra, keep)


def main():
    frozen = json.loads(CONFIG_PATH.read_text())
    scen = S.test_set() + S.ood_set() + S.heldout_set()
    jobs = [(n, sc.name, sc.split, seed, "persistence", None) for sc in scen for n in MAKERS for seed in SEEDS]
    jobs += [("mpc_perfect_forecast", sc.name, sc.split, 0, "perfect", frozen["controller"]) for sc in S.test_set()]
    sweep = (8, 12, 16, 20)
    jobs += [(f"mpc_Np{n}", sc.name, sc.split, 0, "persistence", {**frozen["controller"], "Np": n})
             for n in sweep for sc in S.tuning_set()]
    with ProcessPoolExecutor(2) as ex:
        out = list(ex.map(run_one, jobs))
    with open(ROOT / "docs" / "heldout_log.md", "a") as f:
        for h in S.heldout_set():
            f.write(f"- {dt.datetime.now().isoformat(timespec='seconds')}: `{h.name}` run with "
                    f"{', '.join(MAKERS)} (seeds {SEEDS}) for the Phase 4 report (MPC frozen; no tuning follows)\n")

    def agg(name, sc_name):
        rs = [o for o in out if o[0] == name and o[1] == sc_name and o[4] == "persistence"]
        Js = [o[6] for o in rs]
        ms = [o[5] for o in rs]
        ex = [o[7] for o in rs if o[7]]
        return dict(J=np.mean(Js), J_rng=(min(Js), max(Js)), peak=max(m["peak_T"] for m in ms),
                    mean_T=np.mean([m["mean_T"] for m in ms]), Ks=np.mean([m["Ks_above"] for m in ms]),
                    E=np.mean([m["E_pump_kWh"] + m["E_fw_pump_kWh"] for m in ms]),
                    travel=np.mean([m["travel_pump"] + m["travel_primary"] + m["travel_racks"] for m in ms]),
                    solve_p95=max((e["solve_p95"] for e in ex), default=None),
                    failures=sum(e["failures"] for e in ex) if ex else None)

    head = ["scenario", "split", "controller", "J (mean)", "J range", "peak T (C)", "mean T (C)", "K s above",
            "pumping kWh", "travel"]
    md = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    table = {}
    for sc in scen:
        for n in MAKERS:
            a = agg(n, sc.name)
            table[sc.name, n] = a
            md.append(f"| {sc.name} | {sc.split} | {n} | {a['J']:.3f} | {a['J_rng'][0]:.3f}-{a['J_rng'][1]:.3f} | "
                      f"{a['peak']:.1f} | {a['mean_T']:.1f} | {a['Ks']:.1f} | {a['E']:.3f} | {a['travel']:.1f} |")
    lines = []
    for n in MAKERS:
        test_J = sum(table[sc.name, n]["J"] for sc in S.test_set())
        over = sum(table[sc.name, n]["Ks"] > 0 for sc in scen)
        medE = np.median([table[sc.name, n]["E"] for sc in scen])
        lines.append(f"- `{n}`: J summed over the 8 test scenarios {test_J:.2f}; scenarios with any overshoot "
                     f"{over} of {len(scen)}; median pumping {medE:.3f} kWh per 30 min")
    mpc_runs = [o for o in out if o[0] == "mpc"]
    sp = max(o[7]["solve_p95"] for o in mpc_runs)
    smax = max(o[7]["solve_max"] for o in mpc_runs)
    fails = sum(o[7]["failures"] for o in mpc_runs)
    fb = sum(o[7]["fallbacks"] for o in mpc_runs)
    lines.append(f"- MPC solve time over all {len(mpc_runs)} runs: p95 {sp:.1f} ms, max {smax:.1f} ms (decision every 5 s); "
                 f"QP failures {fails}; interior-point fallbacks {fb}")
    fc = ["| test scenario | J persistence (seed 0) | J perfect forecast | peak T persistence | peak T perfect |",
          "| --- | --- | --- | --- | --- |"]
    for sc in S.test_set():
        p0 = next(o for o in out if o[0] == "mpc" and o[1] == sc.name and o[3] == 0)
        pf = next(o for o in out if o[0] == "mpc_perfect_forecast" and o[1] == sc.name)
        fc.append(f"| {sc.name} | {p0[6]:.3f} | {pf[6]:.3f} | {p0[5]['peak_T']:.1f} | {pf[5]['peak_T']:.1f} |")
    hs = ["| Np (decisions) | horizon (s) | tuning-set J | worst peak T (C) | p95 solve (ms) |", "| --- | --- | --- | --- | --- |"]
    for n in sweep:
        rs = [o for o in out if o[0] == f"mpc_Np{n}"]
        hs.append(f"| {n} | {5 * n} | {sum(o[6] for o in rs):.3f} | {max(o[5]['peak_T'] for o in rs):.1f} | "
                  f"{max(o[7]['solve_p95'] for o in rs):.1f} |")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "phase4_mpc.md").write_text(
        "# Phase 4: frozen MPC vs PID v2 (test, OOD, held-out; 3 noise seeds)\n\nPlaceholder plant parameters. "
        "J = shared cost (analysis/cost.py). Peak T is the worst seed; other columns are seed means.\n\n"
        + "\n".join(lines) + "\n\n" + "\n".join(md) + "\n\n## Value of a perfect load forecast (test set, seed 0)\n\n"
        + "\n".join(fc) + "\n\n## Horizon sweep (tuning set, seed 0; frozen Np = "
        + f"{frozen['controller']['Np']})\n\n" + "\n".join(hs) + "\n")

    keep = {(o[0], o[1]): o[8] for o in out if o[8] is not None and o[4] == "persistence"}
    n = len(scen)
    fig, ax = plt.subplots(-(-n // 3), 3, figsize=(15, 3.1 * -(-n // 3)), sharex=True, sharey=True)
    for a in ax.flat[n:]:
        a.axis("off")
    for a, sc in zip(ax.flat, scen):
        for name in ("open_loop_lean", "pid_v2", "mpc"):
            k = keep[name, sc.name]
            a.plot(k["t"], k["hot"], color=COLORS[name], lw=1.6 if name != "open_loop_lean" else 1.0, label=name)
        for e in sc.events:
            a.axvline(e.t, color=RED, lw=0.8, ls=":")
        a.axhline(85, color=RED, lw=1, ls="--")
        jm, jp = table[sc.name, "mpc"]["J"], table[sc.name, "pid_v2"]["J"]
        em, ep = table[sc.name, "mpc"]["E"], table[sc.name, "pid_v2"]["E"]
        a.set_title(f"{sc.name}  J mpc {jm:.2f} / pid {jp:.2f}; kWh {em:.2f} / {ep:.2f}", fontsize=8.5, loc="left")
        a.set_ylim(40, 120)
        a.grid(alpha=0.25)
    ax.flat[0].legend(frameon=False, fontsize=8, loc="lower right")
    for a in ax[:, 0]:
        a.set_ylabel("Hottest GPU lump (C)")
    for a in ax[-1]:
        a.set_xlabel("Time (s)")
    fig.suptitle("Phase 4: MPC (blue) vs PID v2 (orange) and lean open loop (grey). Red dashed = 85 C limit, "
                 "red dotted = fault", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase4_mpc.png", dpi=100)
    print("\n".join(lines))
    print("\n".join(fc))
    print("\n".join(hs))


if __name__ == "__main__":
    main()
