"""Scenarios: disturbance profiles, faults, and the tuning / test / out-of-distribution split.

Rules (from the coding plan)
- PID gains, MPC weights and RL training may use TUNING scenarios and `sample_training`.
- Reported numbers come from TEST and OOD scenarios only.
- OOD scenarios lie outside RANDOMIZATION (checked by tests/test_sim.py), so RL never trains on them.

Every scenario is fully determined by its definition and seed (reproducible).
Time grid: k = 0..n-1, t = k*dt, inputs held over [t, t + dt).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from plant.params import N_RACKS

DT = 1.0
DURATION = 1800.0          # 30 min episodes for every scenario and every controller (decision D2, provisional)
Q_NOM, TFW_NOM = 100.0, 30.0
LOAD_JITTER_REL = 0.01     # ASSUMED small fluctuation of rack power around its profile (1 sigma)

# Ranges RL training scenarios are drawn from. OOD scenarios must fall outside them.
RANDOMIZATION = dict(
    base_load=(60.0, 110.0),     # kW per rack
    spike_rel=(0.2, 0.6),        # spike height as a fraction of base load
    spike_dur=(120.0, 480.0),    # s
    burst_low=(40.0, 80.0),      # kW per rack
    burst_high=(90.0, 120.0),    # kW per rack
    burst_period=(60.0, 240.0),  # s
    burst_duty=(0.3, 0.7),
    T_fw=(26.0, 34.0),           # C, start and end of any facility-water change
    pump_degradation=(0.0, 0.10),  # fractional loss of shut-off head
    noise_scale=(0.5, 2.0),      # multiplier on the sensor noise in params.py
    stuck_t_fault=(200.0, 1400.0),  # s, time a rack valve freezes (stuck-valve family, added in Phase 5)
)


@dataclass(frozen=True)
class Event:
    t: float
    kind: str           # "pump_degrade" (value = fraction of H0 lost) | "stick" (index = actuator)
    value: float = 0.0
    index: int = -1


@dataclass(frozen=True)
class Scenario:
    name: str
    split: str          # "tuning" | "test" | "ood" | "train"
    Q: np.ndarray       # (n, N_RACKS) kW
    T_fw: np.ndarray    # (n,) C
    events: tuple = ()
    noise_scale: float = 1.0
    seed: int = 0
    meta: dict = field(default_factory=dict)   # the generating parameters (for range checks)
    dt: float = DT

    @property
    def n(self) -> int:
        return len(self.T_fw)


# ---------------------------------------------------------------- profile helpers
def _grid(duration=DURATION, dt=DT):
    return np.arange(0.0, duration, dt)


def _jitter(Q, rng):
    return Q * (1.0 + LOAD_JITTER_REL * rng.standard_normal(Q.shape))


def _square(t, low, high, period, duty, t0=0.0, rise=2.0):
    """Synchronised training bursts: compute phase (high) then communication phase (low), linear edges."""
    ph = np.mod(t - t0, period)
    on = duty * period
    up = np.clip(ph / rise, 0, 1)
    down = np.clip((on - ph) / rise + 1, 0, 1)
    level = np.where(ph < on, np.minimum(up, down), 0.0)
    return np.where(t >= t0, low + (high - low) * level, low)


def _ramp(t, a, b, t0, t1):
    return a + (b - a) * np.clip((t - t0) / (t1 - t0), 0, 1)


# ---------------------------------------------------------------- scenario families
def nominal(name="nominal", split="test", seed=0, base=Q_NOM, T_fw=TFW_NOM, noise_scale=1.0):
    rng = np.random.default_rng(seed)
    t = _grid()
    Q = _jitter(np.full((t.size, N_RACKS), base), rng)
    return Scenario(name, split, Q, np.full(t.size, T_fw), noise_scale=noise_scale, seed=seed,
                    meta=dict(base_load=base, T_fw=T_fw, noise_scale=noise_scale))


def spike(name, split, seed, rack, rel, t_on, dur, base=Q_NOM, T_fw=TFW_NOM):
    rng = np.random.default_rng(seed)
    t = _grid()
    Q = np.full((t.size, N_RACKS), base)
    Q[(t >= t_on) & (t < t_on + dur), rack] *= 1.0 + rel
    return Scenario(name, split, _jitter(Q, rng), np.full(t.size, T_fw), seed=seed,
                    meta=dict(base_load=base, spike_rel=rel, spike_dur=dur, T_fw=T_fw, rack=rack))


def bursts(name, split, seed, low, high, period, duty, T_fw=TFW_NOM, t0=120.0, stagger=0.0,
           noise_scale=1.0, events=(), extra_meta=None):
    """All racks run the same training job: synchronised square-wave load (stagger in s per rack)."""
    rng = np.random.default_rng(seed)
    t = _grid()
    Q = np.stack([_square(t, low, high, period, duty, t0 + i * stagger) for i in range(N_RACKS)], axis=1)
    Tfw = T_fw if np.ndim(T_fw) else np.full(t.size, T_fw)
    meta = dict(burst_low=low, burst_high=high, burst_period=period, burst_duty=duty,
                T_fw=float(np.max(Tfw)), noise_scale=noise_scale)
    meta.update(extra_meta or {})
    return Scenario(name, split, _jitter(Q, rng), Tfw, events=tuple(events), noise_scale=noise_scale,
                    seed=seed, meta=meta)


def ramp(name, split, seed, a, b, t0=300.0, t1=1200.0, T_fw=TFW_NOM):
    rng = np.random.default_rng(seed)
    t = _grid()
    Q = np.repeat(_ramp(t, a, b, t0, t1)[:, None], N_RACKS, axis=1)
    return Scenario(name, split, _jitter(Q, rng), np.full(t.size, T_fw), seed=seed,
                    meta=dict(base_load=b, T_fw=T_fw))


def hot_water(name, split, seed, T0, T1, base=Q_NOM, t0=300.0, t1=900.0):
    rng = np.random.default_rng(seed)
    t = _grid()
    Q = _jitter(np.full((t.size, N_RACKS), base), rng)
    return Scenario(name, split, Q, _ramp(t, T0, T1, t0, t1), seed=seed,
                    meta=dict(base_load=base, T_fw=max(T0, T1)))


def pump_degradation(name, split, seed, frac, t_fault=600.0, base=Q_NOM):
    s = nominal(name, split, seed, base)
    return Scenario(name, split, s.Q, s.T_fw, events=(Event(t_fault, "pump_degrade", value=frac),), seed=seed,
                    meta=dict(base_load=base, pump_degradation=frac, T_fw=TFW_NOM))


def stuck_valve(name, split, seed, rack, t_fault, rel, t_on, dur):
    """A rack valve freezes, then that rack gets a load spike it can no longer answer locally."""
    s = spike(name, split, seed, rack, rel, t_on, dur)
    return Scenario(name, split, s.Q, s.T_fw, events=(Event(t_fault, "stick", index=2 + rack),), seed=seed,
                    meta={**s.meta, "stuck_rack": rack})


# ---------------------------------------------------------------- the fixed sets
def tuning_set() -> list[Scenario]:
    return [
        nominal("tune_nominal", "tuning", seed=11, base=90.0),
        spike("tune_spike", "tuning", 12, rack=0, rel=0.4, t_on=300.0, dur=300.0),
        bursts("tune_bursts", "tuning", 13, low=60.0, high=110.0, period=150.0, duty=0.5),
        ramp("tune_ramp", "tuning", 14, a=70.0, b=105.0),
        hot_water("tune_hot_water", "tuning", 15, T0=29.0, T1=32.0),
        pump_degradation("tune_pump", "tuning", 16, frac=0.05),
        # added 2026-12-05 (decision D7): a stuck valve to tune against; rack, time and spike differ from the test case
        stuck_valve("tune_stuck_valve", "tuning", 17, rack=0, t_fault=450.0, rel=0.45, t_on=800.0, dur=350.0),
    ]


def test_set() -> list[Scenario]:
    return [
        nominal("test_nominal", "test", seed=101),
        spike("test_spike", "test", 102, rack=2, rel=0.55, t_on=420.0, dur=400.0),
        bursts("test_bursts", "test", 103, low=50.0, high=118.0, period=90.0, duty=0.6, stagger=1.0),
        ramp("test_ramp", "test", 104, a=65.0, b=110.0, t0=200.0, t1=1000.0),
        hot_water("test_hot_water", "test", 105, T0=30.0, T1=33.5),
        nominal("test_sensor_noise", "test", seed=106, noise_scale=2.0),
        pump_degradation("test_pump", "test", 107, frac=0.08, t_fault=500.0),
        stuck_valve("test_stuck_valve", "test", 108, rack=1, t_fault=300.0, rel=0.5, t_on=600.0, dur=400.0),
    ]


def ood_set() -> list[Scenario]:
    """Deliberately outside RANDOMIZATION on several axes at once."""
    t = _grid()
    return [
        bursts("ood_hot_fast_bursts", "ood", 201, low=40.0, high=135.0, period=40.0, duty=0.6,
               T_fw=_ramp(t, 34.0, 36.0, 0.0, 600.0),
               events=(Event(900.0, "pump_degrade", value=0.20),), noise_scale=1.0,
               extra_meta=dict(pump_degradation=0.20)),
    ]


def heldout_set() -> list[Scenario]:
    """Held-out fault validation (decision D7). Created 2026-12-05 and locked (tests/test_sim.py checks its
    hash) BEFORE any controller ran on it. `simulate` refuses split 'heldout' unless allow_heldout=True,
    which only scripts/phase3_report.py passes, once, after PID v1 and v2 are frozen.

    Differs from the test and tuning stuck-valve cases in rack (4), fault time (1000 s), load pattern
    (training bursts instead of a spike) and therefore stuck position.
    """
    return [
        bursts("heldout_stuck_valve_bursts", "heldout", 301, low=55.0, high=112.0, period=120.0, duty=0.5,
               stagger=0.5, events=(Event(1000.0, "stick", index=2 + 3),), extra_meta=dict(stuck_rack=3)),
    ]


def scenario_fingerprint(sc: Scenario) -> str:
    import hashlib
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(sc.Q).tobytes())
    h.update(np.ascontiguousarray(sc.T_fw).tobytes())
    h.update(repr((sc.name, sc.split, sc.events, sc.noise_scale, sc.seed, sorted(sc.meta.items()))).encode())
    return h.hexdigest()


def sample_training(rng: np.random.Generator) -> Scenario:
    """Random scenario inside RANDOMIZATION, for RL training (and nothing else).

    Five families, equally likely. The stuck-valve family was added in Phase 5 (2026-12-05) because PID and
    MPC were tuned on a stuck-valve case (decision D7); without it RL would be the only controller never shown
    that fault. Its rack, fault time and underlying load pattern are random, so it does not copy any fixed case.
    """
    R = RANDOMIZATION
    u = lambda key: float(rng.uniform(*R[key]))  # noqa: E731
    seed = int(rng.integers(1_000_000, 2_000_000))
    kind = rng.choice(["spike", "bursts", "hot_water", "pump", "stuck"])
    if kind == "stuck":
        rack, t_fault = int(rng.integers(N_RACKS)), u("stuck_t_fault")
        base = _spike_or_bursts(rng, seed, "train_stuck")
        return replace(base, events=(Event(t_fault, "stick", index=2 + rack),),
                       meta={**base.meta, "stuck_rack": rack, "stuck_t_fault": t_fault})
    if kind == "spike":
        return spike("train_spike", "train", seed, int(rng.integers(N_RACKS)), u("spike_rel"),
                     t_on=float(rng.uniform(100, 900)), dur=u("spike_dur"), base=u("base_load"), T_fw=u("T_fw"))
    if kind == "bursts":
        return bursts("train_bursts", "train", seed, u("burst_low"), u("burst_high"), u("burst_period"),
                      u("burst_duty"), T_fw=u("T_fw"), stagger=float(rng.uniform(0, 3)), noise_scale=u("noise_scale"))
    if kind == "hot_water":
        lo, hi = R["T_fw"]
        T0 = float(rng.uniform(lo, hi - 1))
        return hot_water("train_hot_water", "train", seed, T0, float(rng.uniform(T0, hi)), base=u("base_load"))
    return pump_degradation("train_pump", "train", seed, u("pump_degradation"),
                            t_fault=float(rng.uniform(200, 1200)), base=u("base_load"))


def _spike_or_bursts(rng, seed, name) -> Scenario:
    R = RANDOMIZATION
    u = lambda key: float(rng.uniform(*R[key]))  # noqa: E731
    if rng.random() < 0.5:
        return spike(name, "train", seed, int(rng.integers(N_RACKS)), u("spike_rel"),
                     t_on=float(rng.uniform(100, 1500)), dur=u("spike_dur"), base=u("base_load"), T_fw=u("T_fw"))
    return bursts(name, "train", seed, u("burst_low"), u("burst_high"), u("burst_period"), u("burst_duty"),
                  T_fw=u("T_fw"), stagger=float(rng.uniform(0, 3)), noise_scale=u("noise_scale"))


def all_fixed() -> list[Scenario]:
    return tuning_set() + test_set() + ood_set()
