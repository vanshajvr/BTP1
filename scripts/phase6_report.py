"""Phase 6: comparison and analysis of the FROZEN controllers (nothing is tuned or trained here).

1. Comparison: PID v1, PID v2, MPC, RL and the lean open loop on the test, OOD and held-out scenarios,
   3 sensor-noise seeds (held-out runs are logged in docs/heldout_log.md).
2. Matched temperature: energy-temperature fronts. PID v2's GPU setpoint and MPC's safety margin are swept
   (every other setting stays frozen); RL and PID v1 are single points. Energies are compared at the same mean
   GPU temperature by linear interpolation along each front. Test scenarios, noise seed 0.
3. Sensitivity: one-at-a-time +-20 % on five ASSUMED parameters of the TRUE plant (controllers keep their
   nominal design values), test scenarios, noise seed 0.
4. Failure analysis figure: PID v1 stuck valve, RL out of distribution, RL chatter in a load spike.

Writes results/phase6_comparison.md, results/phase6_runs.csv and figures/phase6_*.png.
"""
from pathlib import Path
import csv
import datetime as dt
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
from controllers.pid import CDUPID, load_config  # noqa: E402
from controllers.rl import RLController  # noqa: E402
from plant.params import values  # noqa: E402
from sim import scenarios as S  # noqa: E402
from sim.run_sim import simulate  # noqa: E402

warnings.filterwarnings("ignore")
SEEDS = (0, 1, 2)
MAIN = ("pid_v1", "pid_v2", "mpc", "rl_sac", "open_loop_lean")
COLORS = {"pid_v1": "#b9770e", "pid_v2": "#e07b39", "mpc": "#2a78d6", "rl_sac": "#1a9e77",
          "open_loop_lean": "#6f6f68"}
LABEL = {"pid_v1": "PID v1", "pid_v2": "PID v2", "mpc": "MPC", "rl_sac": "RL (SAC)", "open_loop_lean": "Lean open loop"}
RED = "#c0392b"
PID_SP_SWEEP = (72.0, 74.0, 78.0, 80.0, 82.0)          # PID v2 GPU setpoint, C (frozen 76.5)
MPC_MARGIN_SWEEP = (3.0, 5.0, 7.0, 9.0)                # MPC margin below 85 C, K (frozen 1.32)
SENS = {                                               # name -> parameters scaled together
    "R0 (cold-plate resistance)": ("R0",),
    "Cj (GPU heat capacity)": ("Cj",),
    "H0 (pump head)": ("H0",),
    "UA0 (heat-exchanger conductance)": ("UA0",),
    "pipe mass (transport delay)": ("M_sup", "M_ret"),
}
SENS_CTRL = ("pid_v2", "mpc", "rl_sac")
TRACE = {("pid_v1", "test_stuck_valve"), ("pid_v2", "test_stuck_valve"), ("mpc", "ood_hot_fast_bursts"),
         ("rl_sac", "ood_hot_fast_bursts"), ("mpc", "test_spike"), ("rl_sac", "test_spike")}
ALL_SC = {s.name: s for s in S.test_set() + S.ood_set() + S.heldout_set()}
SCEN = list(ALL_SC)          # scenarios in the comparison; --smoke drops the held-out case (never run, never logged)
HELD = "heldout_stuck_valve_bursts"


def make(ctrl, knob):
    if ctrl == "pid_v1":
        return CDUPID(version="v1")
    if ctrl == "pid_v2":
        if knob is None:
            return CDUPID(version="v2")
        fz = load_config("v2")
        c = CDUPID({**fz["controller"], "T_gpu_sp": knob}, fz.get("schedules"), "v2")
        return c
    if ctrl == "mpc":
        return MPC() if knob is None else MPC({**MPC().cfg, "margin": knob})
    if ctrl == "rl_sac":
        return RLController()
    return LeanConstant()


def run(job):
    part, ctrl, knob, sc_name, seed, sens = job
    sc = ALL_SC[sc_name]
    ov = None
    if sens is not None:
        name, f = sens
        nom = values()
        ov = {k: nom[k] * f for k in SENS[name]}
    lg = simulate(make(ctrl, knob), sc, seed=seed, plant_overrides=ov, allow_heldout=sc.split == "heldout")
    m = compute(lg)
    tr = None
    if part == "cmp" and seed == 0 and (ctrl, sc_name) in TRACE:
        tr = dict(t=lg["t"], T=lg["T_gpu"], pos=lg["pos"], cmd=lg["cmd"])
    return job, m, episode_cost(m), tr


def jobs():
    J = [("cmp", c, None, s, seed, None) for s in SCEN for c in MAIN for seed in SEEDS]
    J += [("front", "pid_v2", sp, s.name, 0, None) for sp in PID_SP_SWEEP for s in S.test_set()]
    J += [("front", "mpc", mg, s.name, 0, None) for mg in MPC_MARGIN_SWEEP for s in S.test_set()]
    J += [("sens", c, None, s.name, 0, (n, f)) for n in SENS for f in (0.8, 1.2) for c in SENS_CTRL
          for s in S.test_set()]
    # MPC jobs are the slow ones: start them first so both workers stay busy to the end
    return sorted(J, key=lambda j: j[1] != "mpc")


def energy(m):
    return m["E_pump_kWh"] + m["E_fw_pump_kWh"]


def main(smoke: bool = False):
    with ProcessPoolExecutor(2) as ex:
        out = list(ex.map(run, jobs(), chunksize=1))
    if not smoke:
      with open(ROOT / "docs" / "heldout_log.md", "a") as f:
        for h in S.heldout_set():
            f.write(f"- {dt.datetime.now().isoformat(timespec='seconds')}: `{h.name}` run with "
                    f"{', '.join(MAIN)} (seeds {SEEDS}) for the Phase 6 comparison (all controllers frozen)\n")
    global RES, FIG
    RES = ROOT / "results" / ("smoke" if smoke else "")
    FIG = ROOT / "figures" / ("smoke" if smoke else "")
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    with open(RES / "phase6_runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["part", "controller", "knob", "scenario", "seed", "sensitivity", "J", "peak_T", "mean_T",
                    "Ks_above", "kWh", "travel", "cycles_ge_2K", "max_swing"])
        for (part, c, knob, s, seed, sens), m, J, _ in out:
            w.writerow([part, c, knob, s, seed, f"{sens[0]} x{sens[1]}" if sens else "", f"{J:.5f}",
                        f"{m['peak_T']:.3f}", f"{m['mean_T']:.3f}", f"{m['Ks_above']:.3f}", f"{energy(m):.5f}",
                        f"{m['travel_pump'] + m['travel_primary'] + m['travel_racks']:.3f}", m["cycles_ge_thr"],
                        f"{m['max_swing']:.3f}"])

    cmp_ = [o for o in out if o[0][0] == "cmp"]
    traces = {(o[0][1], o[0][3]): o[3] for o in cmp_ if o[3] is not None}

    def runs(c, s, seeds=SEEDS):
        return [o for o in cmp_ if o[0][1] == c and o[0][3] == s and o[0][4] in seeds]

    def agg(c, s):
        rs = runs(c, s)
        ms = [o[1] for o in rs]
        return dict(J=np.mean([o[2] for o in rs]), peak=max(m["peak_T"] for m in ms),
                    mean_T=np.mean([m["mean_T"] for m in ms]), Ks=np.mean([m["Ks_above"] for m in ms]),
                    E=np.mean([energy(m) for m in ms]),
                    travel=np.mean([m["travel_pump"] + m["travel_primary"] + m["travel_racks"] for m in ms]),
                    cyc=np.mean([m["cycles_ge_thr"] for m in ms]), swing=max(m["max_swing"] for m in ms),
                    c95=max(m["compute_ms_p95"] for m in ms))

    T = {(c, s): agg(c, s) for c in MAIN for s in SCEN}
    test = [s.name for s in S.test_set()]
    md = [f"# Phase 6: comparison of the frozen controllers\n",
          "Placeholder plant parameters (35 of 39 ASSUMED). J = shared cost (`analysis/cost.py`): pumping kWh + "
          f"0.01 per K s above 85 C + 0.002 per unit of actuator travel. Seed means over {len(SEEDS)} sensor-noise "
          "seed(s) unless "
          "stated; peak T and largest swing are the worst seed.\n", "## 1. Summary\n",
          f"| Controller | Test J (sum of 8) | OOD J | Held-out J | Scenarios with overshoot (of {len(SCEN)}) | "
          "Worst peak T (C) "
          "| Median pumping kWh / 30 min | Median of mean GPU T (C) | Thermal cycles >= 2 K (test sum) | "
          "Travel (test sum) | Compute p95 (ms) |", "|" + " --- |" * 11]
    summary = {}
    for c in MAIN:
        r = dict(test=sum(T[c, s]["J"] for s in test), ood=T[c, "ood_hot_fast_bursts"]["J"],
                 held=T[c, HELD]["J"] if HELD in SCEN else np.nan, over=sum(T[c, s]["Ks"] > 0 for s in SCEN),
                 peak=max(T[c, s]["peak"] for s in SCEN), E=np.median([T[c, s]["E"] for s in SCEN]),
                 Tm=np.median([T[c, s]["mean_T"] for s in test]), cyc=sum(T[c, s]["cyc"] for s in test),
                 trav=sum(T[c, s]["travel"] for s in test), c95=max(T[c, s]["c95"] for s in SCEN))
        summary[c] = r
        md.append(f"| {LABEL[c]} | {r['test']:.2f} | {r['ood']:.2f} | {r['held']:.2f} | {r['over']} | "
                  f"{r['peak']:.1f} | {r['E']:.3f} | {r['Tm']:.1f} | {r['cyc']:.0f} | {r['trav']:.0f} | "
                  f"{r['c95']:.2f} |")
    md += ["\n## 2. Every scenario\n", "| Scenario | Controller | J | Peak T (C) | Mean T (C) | K s above | kWh | "
           "Travel | Cycles >= 2 K |", "|" + " --- |" * 9]
    for s in SCEN:
        for c in MAIN:
            a = T[c, s]
            md.append(f"| {s} | {LABEL[c]} | {a['J']:.3f} | {a['peak']:.1f} | {a['mean_T']:.1f} | {a['Ks']:.1f} | "
                      f"{a['E']:.3f} | {a['travel']:.0f} | {a['cyc']:.0f} |")

    # ---------------------------------------------------------------- 2. matched temperature
    def point(rows):
        return (np.mean([o[1]["mean_T"] for o in rows]), sum(energy(o[1]) for o in rows),
                sum(o[1]["Ks_above"] for o in rows), sum(o[2] for o in rows))

    seed0 = {c: point([o for s in test for o in runs(c, s, (0,))]) for c in MAIN}
    front = {"pid_v2": [(load_config("v2")["controller"]["T_gpu_sp"], *seed0["pid_v2"])],
             "mpc": [(MPC().cfg["margin"], *seed0["mpc"])]}
    for c, knobs in (("pid_v2", PID_SP_SWEEP), ("mpc", MPC_MARGIN_SWEEP)):
        for k in knobs:
            rows = [o for o in out if o[0][0] == "front" and o[0][1] == c and o[0][2] == k]
            front[c].append((k, *point(rows)))
        front[c].sort(key=lambda r: r[1])

    def at(c, Tq, col=2):
        xs, ys = [r[1] for r in front[c]], [r[col] for r in front[c]]
        return float(np.interp(Tq, xs, ys)) if xs[0] <= Tq <= xs[-1] else np.nan

    md += ["\n## 3. Energy at matched GPU temperature (test set, noise seed 0)\n",
           "Each front sweeps one knob with every other setting frozen: PID v2's GPU setpoint, MPC's margin below "
           "85 C. Mean T is the GPU temperature averaged over racks, time and the 8 test scenarios; kWh is pumping "
           "summed over them. A re-tuned PID at another setpoint could do slightly better than its swept front.\n",
           "| Front point | Knob | Mean GPU T (C) | Pumping kWh (8 scenarios) | K s above | J |", "|" + " --- |" * 6]
    for c, unit in (("pid_v2", "setpoint C"), ("mpc", "margin K")):
        for k, x, y, ks, J in front[c]:
            md.append(f"| {LABEL[c]} | {unit} {k:.1f} | {x:.2f} | {y:.3f} | {ks:.1f} | {J:.3f} |")
    for c in ("rl_sac", "pid_v1"):
        x, y, ks, J = seed0[c]
        md.append(f"| {LABEL[c]} (frozen) | - | {x:.2f} | {y:.3f} | {ks:.1f} | {J:.3f} |")
    md += ["", "Energy read off each front at the same mean GPU temperature (linear interpolation between swept points). "
           "The K s in brackets is the overshoot interpolated the same way: a front point with large overshoot is not "
           "a safe way to run at that temperature.\n",
           "| At mean GPU temperature | PID v2 front kWh (K s) | MPC front kWh (K s) | RL kWh (K s) | "
           "MPC saving vs PID v2 | RL saving vs PID v2 |", "|" + " --- |" * 6]
    matched = []
    warm_safe = max(r[1] for r in front["pid_v2"] if r[3] <= 25.0)     # warmest PID v2 point with <= 25 K s
    for lab, Tq in (("RL's operating point", seed0["rl_sac"][0]), ("PID v2 frozen", seed0["pid_v2"][0]),
                    ("PID v2 warmest near-safe setpoint", warm_safe), ("MPC frozen", seed0["mpc"][0])):
        p, mp = at("pid_v2", Tq), at("mpc", Tq)
        pk, mk = at("pid_v2", Tq, 3), at("mpc", Tq, 3)
        isrl = lab.startswith("RL")
        rl, rk = (seed0["rl_sac"][1], seed0["rl_sac"][2]) if isrl else (np.nan, np.nan)
        matched.append((lab, Tq, p, mp, rl, pk, mk))
        fmt = lambda v, k: "outside front" if np.isnan(v) else f"{v:.3f} ({k:.0f})"  # noqa: E731
        sv = lambda a: "-" if np.isnan(a) or np.isnan(p) else f"{100 * (1 - a / p):.0f} %"  # noqa: E731
        md.append(f"| {lab}, {Tq:.1f} C | {fmt(p, pk)} | {fmt(mp, mk)} | {fmt(rl, rk)} | {sv(mp)} | {sv(rl)} |")

    # ---------------------------------------------------------------- 3. sensitivity
    md += ["\n## 4. Sensitivity: one parameter of the true plant at 0.8x and 1.2x (test set, noise seed 0)\n",
           "Controllers keep their nominal design values. Test J summed over 8 scenarios; overshoot = K s above 85 C "
           "summed; peak = worst scenario.\n",
           "| Parameter | Factor | " + " | ".join(f"{LABEL[c]} J / K s / peak" for c in SENS_CTRL) + " |",
           "|" + " --- |" * (2 + len(SENS_CTRL))]
    nomrow = []
    for c in SENS_CTRL:
        rs = [o for s in test for o in runs(c, s, (0,))]
        nomrow.append(f"{sum(o[2] for o in rs):.2f} / {sum(o[1]['Ks_above'] for o in rs):.1f} / "
                      f"{max(o[1]['peak_T'] for o in rs):.1f}")
    md.append("| nominal | 1.0 | " + " | ".join(nomrow) + " |")
    sens_J = {}
    for n in SENS:
        for f in (0.8, 1.2):
            cells = []
            for c in SENS_CTRL:
                rs = [o for o in out if o[0][0] == "sens" and o[0][1] == c and o[0][5] == (n, f)]
                J, ks, pk = sum(o[2] for o in rs), sum(o[1]["Ks_above"] for o in rs), max(o[1]["peak_T"] for o in rs)
                sens_J[n, f, c] = (J, ks, pk)
                cells.append(f"{J:.2f} / {ks:.1f} / {pk:.1f}")
            md.append(f"| {n} | {f} | " + " | ".join(cells) + " |")
    (RES / "phase6_comparison.md").write_text("\n".join(md) + "\n")

    # ---------------------------------------------------------------- figures
    fig_fronts(front, seed0, matched)
    fig_sens(sens_J, {c: summary_seed0(runs, c, test) for c in SENS_CTRL})
    fig_failures(traces, T)
    for c in MAIN:
        r = summary[c]
        print(f"{LABEL[c]:15s} test J {r['test']:.2f}  OOD {r['ood']:.2f}  held {r['held']:.2f}  over {r['over']}  "
              f"E {r['E']:.3f}  T {r['Tm']:.1f}")
    for m in matched:
        print(m)


def summary_seed0(runs, c, test):
    rs = [o for s in test for o in runs(c, s, (0,))]
    return sum(o[2] for o in rs), sum(o[1]["Ks_above"] for o in rs)


def fig_fronts(front, seed0, matched):
    fig, a = plt.subplots(figsize=(8.2, 4.8))
    for c, lab in (("pid_v2", "setpoint"), ("mpc", "margin")):
        xs, ys = [r[1] for r in front[c]], [r[2] for r in front[c]]
        a.plot(xs, ys, "-o", color=COLORS[c], ms=4, lw=1.6, label=f"{LABEL[c]}: {lab} swept")
        frozen = load_config("v2")["controller"]["T_gpu_sp"] if c == "pid_v2" else MPC().cfg["margin"]
        for k, x, y, ks, J in front[c]:
            if abs(k - frozen) < 1e-9:
                a.plot(x, y, "o", ms=11, mfc="none", mec=COLORS[c], mew=1.6)
            if ks > 0:
                a.annotate(f"{ks:.0f} K s over", (x, y), textcoords="offset points", xytext=(4, 6), fontsize=7,
                           color=RED)
    for c in ("rl_sac", "pid_v1"):
        x, y, ks, J = seed0[c]
        a.plot(x, y, "D" if c == "rl_sac" else "s", ms=8, color=COLORS[c], label=f"{LABEL[c]} (frozen)")
    Tq = matched[0][1]
    a.axvline(Tq, color=COLORS["rl_sac"], lw=0.8, ls=":")
    a.set_xlabel("Mean GPU temperature over the 8 test scenarios (C)")
    a.set_ylabel("Pumping energy, 8 test scenarios (kWh)")
    a.set_title("Energy at matched temperature: each line is one controller with one knob swept\n"
                "ringed = frozen setting; dotted = RL's operating temperature", fontsize=9.5, loc="left")
    a.grid(alpha=0.25)
    a.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "phase6_fronts.png", dpi=110)


def fig_sens(sens_J, nominal):
    names = list(SENS)
    fig, axes = plt.subplots(1, len(SENS_CTRL), figsize=(13, 4.2), sharey=True)
    y = np.arange(len(names))
    for a, c in zip(axes, SENS_CTRL):
        J0 = nominal[c][0]
        lo = [sens_J[n, 0.8, c][0] - J0 for n in names]
        hi = [sens_J[n, 1.2, c][0] - J0 for n in names]
        a.barh(y + 0.18, lo, 0.36, color="#8fb8de", label="0.8x")
        a.barh(y - 0.18, hi, 0.36, color="#1f4e79", label="1.2x")
        for n, yy in zip(names, y):
            for f, off in ((0.8, 0.18), (1.2, -0.18)):
                ks = sens_J[n, f, c][1]
                if ks >= 0.5:
                    a.annotate(f"{ks:.0f} K s", (sens_J[n, f, c][0] - J0, yy + off), xytext=(3, -3),
                               textcoords="offset points", fontsize=7, color=RED)
        a.axvline(0, color="k", lw=0.8)
        a.set_title(f"{LABEL[c]} (nominal test J {J0:.2f})", fontsize=9.5, loc="left")
        a.set_xlabel("Change in test J vs nominal plant")
        a.grid(alpha=0.25, axis="x")
    axes[0].set_yticks(y, names, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("One-at-a-time sensitivity of the true plant (+-20 %); red labels = K s above 85 C", fontsize=10,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "phase6_sensitivity.png", dpi=105)


def fig_failures(tr, T):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    a = ax[0]
    sv = {s.name: s for s in S.test_set()}["test_stuck_valve"]
    rack = 1
    for c in ("pid_v1", "pid_v2"):
        k = tr[c, "test_stuck_valve"]
        a.plot(k["t"], k["T"][:, rack], color=COLORS[c], lw=1.5, label=f"{LABEL[c]}, stuck rack")
    a.axhline(85, color=RED, ls="--", lw=1)
    for e in sv.events:
        a.axvline(e.t, color=RED, ls=":", lw=0.8)
    a.set_title(f"PID v1 overheats the stuck rack (v1 {T['pid_v1', 'test_stuck_valve']['Ks']:.0f} K s, "
                f"v2 {T['pid_v2', 'test_stuck_valve']['Ks']:.1f} K s)", fontsize=9, loc="left")
    a.set_ylabel("GPU lump temperature (C)")
    a.legend(frameon=False, fontsize=8)
    a = ax[1]
    for c in ("mpc", "rl_sac"):
        k = tr[c, "ood_hot_fast_bursts"]
        m = (k["t"] >= 900) & (k["t"] <= 1500)
        a.plot(k["t"][m], k["T"].max(axis=1)[m], color=COLORS[c], lw=1.4, label=LABEL[c])
    a.axhline(85, color=RED, ls="--", lw=1)
    a.set_title(f"Out of distribution: RL {T['rl_sac', 'ood_hot_fast_bursts']['Ks']:.1f} K s over, "
                f"MPC {T['mpc', 'ood_hot_fast_bursts']['Ks']:.1f} K s", fontsize=9, loc="left")
    a.set_ylabel("Hottest GPU lump (C)")
    a.legend(frameon=False, fontsize=8)
    a = ax[2]
    for c, ls in (("mpc", "-"), ("rl_sac", "-")):
        k = tr[c, "test_spike"]
        m = (k["t"] >= 300) & (k["t"] <= 1300)
        a.plot(k["t"][m], k["pos"][m, 0], color=COLORS[c], lw=1.3, ls=ls, label=f"{LABEL[c]} pump speed")
        a.plot(k["t"][m], k["pos"][m, 2:].min(axis=1), color=COLORS[c], lw=0.9, ls=":",
               label=f"{LABEL[c]} most-closed rack valve")
    a.set_title(f"Load spike: RL moves its actuators more (travel {T['rl_sac', 'test_spike']['travel']:.0f} vs "
                f"MPC {T['mpc', 'test_spike']['travel']:.0f})", fontsize=9, loc="left")
    a.set_ylabel("Position (fraction)")
    a.set_ylim(0.25, 1.22)
    a.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)
    for a in ax:
        a.set_xlabel("Time (s)")
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "phase6_failures.png", dpi=105)


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv     # quick pipeline check: noise seed 0 only, NO held-out run, outputs to */smoke/
    if smoke:
        SEEDS = (0,)
        SCEN = [s for s in SCEN if ALL_SC[s].split != "heldout"]
    main(smoke)
