"""Phase 5 report: the FROZEN RL policy (models/rl_sac.npz) beside MPC, PID v2 and the lean open loop.

- Test, OOD and held-out scenarios, 3 sensor-noise seeds (held-out runs are logged in docs/heldout_log.md).
- Seed spread: the best checkpoint of EVERY training seed on the test set (seed 0 noise), so the reported
  controller is not a lucky seed in disguise.
- Learning curves: tuning-set score vs training steps for every seed, with PID v2 and MPC for reference.
Writes results/phase5_rl.md, figures/phase5_rl.png and figures/phase5_learning.png. Never retrain after
reading this.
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
from controllers.baselines import LeanConstant  # noqa: E402
from controllers.mpc import MPC  # noqa: E402
from controllers.pid import CDUPID  # noqa: E402
from controllers.rl import DEFAULT_MODEL, RLController  # noqa: E402
from sim import scenarios as S  # noqa: E402
from sim.run_sim import simulate  # noqa: E402

warnings.filterwarnings("ignore")
SEEDS = (0, 1, 2)
CFG = json.loads((ROOT / "configs" / "rl.json").read_text())
COLORS = {"rl_sac": "#1a9e77", "mpc": "#2a78d6", "pid_v2": "#e07b39", "open_loop_lean": "#6f6f68"}
RED = "#c0392b"
MAKERS = {"rl_sac": lambda: RLController(), "mpc": lambda: MPC(), "pid_v2": lambda: CDUPID(version="v2"),
          "open_loop_lean": LeanConstant}


def run_one(args):
    name, sc_name, split, seed, model = args
    sc = {s.name: s for s in S.test_set() + S.ood_set() + S.heldout_set()}[sc_name]
    ctrl = RLController(ROOT / model, name=name) if model else MAKERS[name]()
    lg = simulate(ctrl, sc, seed=seed, allow_heldout=split == "heldout")
    m = compute(lg)
    keep = dict(t=lg["t"], hot=lg["T_gpu"].max(axis=1), P=lg["P_pump"] + lg["P_fw_pump"], pos=lg["pos"]) \
        if seed == 0 and model is None else None
    return name, sc_name, split, seed, m, episode_cost(m), float(np.percentile(lg["compute_s"], 99) * 1e3), keep


def plot_learning():
    fig, a = plt.subplots(figsize=(8, 4.2))
    for s in CFG["seeds"]:
        h = json.loads((ROOT / s["history"]).read_text())["history"]
        a.plot([r["step"] / 1e3 for r in h], [r["J"] for r in h], lw=1.2, alpha=0.9, label=f"seed {s['seed']}")
        b = min(h, key=lambda r: r["J"])
        a.plot(b["step"] / 1e3, b["J"], "o", ms=4, color=a.lines[-1].get_color())
    a.axhline(CFG["reference_tuning_J"]["pid_v2"], color=COLORS["pid_v2"], ls="--", lw=1.2, label="PID v2 (tuned)")
    a.axhline(CFG["reference_tuning_J"]["mpc"], color=COLORS["mpc"], ls="--", lw=1.2, label="MPC (tuned)")
    a.set_yscale("log")
    a.set_ylim(0.8, 40)
    a.set_xlabel("Training steps (thousands of 5 s decisions)")
    a.set_ylabel("Tuning-set score J (log)")
    a.set_title("RL learning curves on the robust tuning objective (lower is better)\n"
                "dots = selected checkpoint per seed; first scores (10k steps, J > 2,000) are off scale",
                fontsize=9, loc="left")
    a.grid(alpha=0.25, which="both")
    a.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase5_learning.png", dpi=110)


def main():
    scen = S.test_set() + S.ood_set() + S.heldout_set()
    jobs = [(n, sc.name, sc.split, seed, None) for sc in scen for n in MAKERS for seed in SEEDS]
    seed_models = {f"rl_seed{s['seed']}": s["model"] for s in CFG["seeds"]}
    jobs += [(n, sc.name, sc.split, 0, path) for n, path in seed_models.items() for sc in S.test_set()]
    with ProcessPoolExecutor(2) as ex:
        out = list(ex.map(run_one, jobs))
    with open(ROOT / "docs" / "heldout_log.md", "a") as f:
        for h in S.heldout_set():
            f.write(f"- {dt.datetime.now().isoformat(timespec='seconds')}: `{h.name}` run with "
                    f"{', '.join(MAKERS)} (seeds {SEEDS}) for the Phase 5 report (RL frozen; no training follows)\n")

    def agg(name, sc_name):
        rs = [o for o in out if o[0] == name and o[1] == sc_name]
        Js, ms = [o[5] for o in rs], [o[4] for o in rs]
        return dict(J=np.mean(Js), J_rng=(min(Js), max(Js)), peak=max(m["peak_T"] for m in ms),
                    mean_T=np.mean([m["mean_T"] for m in ms]), Ks=np.mean([m["Ks_above"] for m in ms]),
                    E=np.mean([m["E_pump_kWh"] + m["E_fw_pump_kWh"] for m in ms]),
                    travel=np.mean([m["travel_pump"] + m["travel_primary"] + m["travel_racks"] for m in ms]),
                    cycles=np.mean([m["n_cycles"] for m in ms]) if "n_cycles" in ms[0] else np.nan,
                    c99=max(o[6] for o in rs))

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
        medT = np.median([table[sc.name, n]["mean_T"] for sc in S.test_set()])
        c99 = max(table[sc.name, n]["c99"] for sc in scen)
        lines.append(f"- `{n}`: J summed over the 8 test scenarios {test_J:.2f}; scenarios with any overshoot "
                     f"{over} of {len(scen)}; median pumping {medE:.3f} kWh per 30 min; median mean GPU temperature "
                     f"{medT:.1f} C; p99 compute per call {c99:.2f} ms")

    sd = ["| training seed | tuning-set J (best checkpoint) | at step | test-set J (8 scenarios, noise seed 0) | "
          "test scenarios with overshoot |", "| --- | --- | --- | --- | --- |"]
    seed_test = {}
    for s in CFG["seeds"]:
        n = f"rl_seed{s['seed']}"
        rs = [o for o in out if o[0] == n]
        seed_test[s["seed"]] = sum(o[5] for o in rs)
        mark = " (selected)" if s["seed"] == CFG["selected_seed"] else ""
        sd.append(f"| {s['seed']}{mark} | {s['tuning_J']:.3f} | {s['step']} | {seed_test[s['seed']]:.2f} | "
                  f"{sum(o[4]['Ks_above'] > 0 for o in rs)} of 8 |")
    v = np.array(list(seed_test.values()))
    sd.append(f"\nAcross seeds: test-set J median {np.median(v):.2f}, min {v.min():.2f}, max {v.max():.2f}.")

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "phase5_rl.md").write_text(
        "# Phase 5: frozen RL (SAC) vs MPC and PID v2 (test, OOD, held-out; 3 noise seeds)\n\nPlaceholder plant "
        "parameters. J = shared cost (analysis/cost.py). Peak T is the worst seed; other columns are seed means.\n\n"
        + "\n".join(lines) + "\n\n" + "\n".join(md) + "\n\n## Every training seed on the test set\n\n"
        + "\n".join(sd) + "\n")

    keep = {(o[0], o[1]): o[7] for o in out if o[7] is not None}
    n = len(scen)
    fig, ax = plt.subplots(-(-n // 3), 3, figsize=(15, 3.1 * -(-n // 3)), sharex=True, sharey=True)
    for a in ax.flat[n:]:
        a.axis("off")
    for a, sc in zip(ax.flat, scen):
        for name in ("open_loop_lean", "pid_v2", "mpc", "rl_sac"):
            k = keep[name, sc.name]
            a.plot(k["t"], k["hot"], color=COLORS[name], lw=1.0 if name == "open_loop_lean" else 1.5, label=name)
        for e in sc.events:
            a.axvline(e.t, color=RED, lw=0.8, ls=":")
        a.axhline(85, color=RED, lw=1, ls="--")
        jr, jm, jp = (table[sc.name, c]["J"] for c in ("rl_sac", "mpc", "pid_v2"))
        a.set_title(f"{sc.name}  J rl {jr:.2f} / mpc {jm:.2f} / pid {jp:.2f}", fontsize=8.5, loc="left")
        a.set_ylim(40, 120)
        a.grid(alpha=0.25)
    ax.flat[0].legend(frameon=False, fontsize=8, loc="lower right")
    for a in ax[:, 0]:
        a.set_ylabel("Hottest GPU lump (C)")
    for a in ax[-1]:
        a.set_xlabel("Time (s)")
    fig.suptitle("Phase 5: RL (green) vs MPC (blue), PID v2 (orange), lean open loop (grey). Red dashed = 85 C "
                 "limit, red dotted = fault", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase5_rl.png", dpi=100)

    plot_learning()
    print("\n".join(lines))
    print("\n".join(sd))


if __name__ == "__main__":
    assert DEFAULT_MODEL.exists(), "train first: python scripts/phase5_train.py"
    main()
