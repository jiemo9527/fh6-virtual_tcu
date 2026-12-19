"""Rough-road / short-airtime upshift recovery.

High-speed driving over undulating tarmac makes ``accel_y`` dip to -7..-16
while every wheel is still on the ground. The accel-only airtime detector read
that as flight, froze every shift, then armed a landing upshift hold; the
holds chained from one undulation to the next and the engine sat on the fuel
cut (2026-12-19 replay: up to 0.9 s per crest in 4th at ~230 km/h).

These tests pin the root-cause fixes:

* suspension travel gates the airborne / unweighted states;
* the accel_y hysteresis band can no longer latch AIRBORNE;
* landing recovery only arms after a real flight;
* every transient hold may postpone a due upshift only for a bounded time,
  and only releases while RPM agrees with road speed;
* an unacknowledged upshift cannot extend its pending lock forever.
"""

from pathlib import Path

import pytest
import virtual_tcu.logic.tcu as tcu_module
from tests.conftest import REPO_ROOT, FakeOutput, make_telemetry
from virtual_tcu.config.store import ConfigStore
from virtual_tcu.detectors.airtime import AirtimeDetector
from virtual_tcu.logic.tcu import TCULogic
from virtual_tcu.storage.profiles import ProfileStore
from virtual_tcu.telemetry.logger import TelemetryLogger
from virtual_tcu.telemetry.parser import parse_fh6_packet
from virtual_tcu.telemetry.replay_reader import iter_replay_records

LOADED = {"susp_fl": 0.25, "susp_fr": 0.25, "susp_rl": 0.55, "susp_rr": 0.55}
FRONT_UNLOADED = {"susp_fl": 0.01, "susp_fr": 0.0, "susp_rl": 0.40, "susp_rr": 0.38}
ALL_UNLOADED = {"susp_fl": 0.0, "susp_fr": 0.0, "susp_rl": 0.0, "susp_rr": 0.0}

GEAR4_RATIO = 44.0  # conftest seed ratios: {..., 4: 44.0, 5: 35.0, ...}
DT = 0.016


def _frame(speed_kmh: float, rpm_pct: float, gear: int = 4, **kw):
    return make_telemetry(
        speed_ms=speed_kmh / 3.6,
        current_rpm=rpm_pct * 8000.0,
        gear=gear,
        accel_raw=255,
        brake_raw=0,
        **kw,
    )


def _coupled_speed(rpm_pct: float, ratio: float = GEAR4_RATIO) -> float:
    return rpm_pct * 8000.0 / ratio


def _make(make_logic, mode: str = "RACE", airtime: bool = True) -> TCULogic:
    tcu = make_logic(mode)
    tcu._config.set("feat_airtime_lock", airtime)
    tcu._config.set("feat_landing_recovery", True)
    tcu._config.set("feat_drive_style", False)
    tcu._config.set("feat_power_curve", False)
    return tcu


def _step(tcu, out, clock, td, dt: float = DT):
    clock.now += dt
    out.now = clock.now
    tcu.process(td)


def _ups(out) -> list[float]:
    return [t for kind, t in out.shifts if kind == "UP"]


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


def test_compressed_suspension_is_never_airborne():
    """accel_y deep in free-fall territory over loaded suspension = a crest
    or grade transition on the ground, not flight."""
    det = AirtimeDetector()
    td = make_telemetry(speed_ms=230 / 3.6, accel_y=-12.0, **LOADED)
    now = 0.0
    for _ in range(40):
        now += DT
        det.update(td, now)
    assert not det.is_airborne
    assert not det.is_unweighted


def test_unloaded_suspension_with_freefall_is_airborne():
    det = AirtimeDetector()
    td = make_telemetry(speed_ms=200 / 3.6, accel_y=-12.5, **ALL_UNLOADED)
    now = 0.0
    for _ in range(5):
        now += DT
        det.update(td, now)
    assert det.is_airborne


def test_partly_unloaded_crest_is_unweighted_not_airborne():
    det = AirtimeDetector()
    td = make_telemetry(speed_ms=200 / 3.6, accel_y=-7.0, **FRONT_UNLOADED)
    det.update(td, DT)
    assert det.is_unweighted
    for i in range(10):
        det.update(td, DT * (i + 2))
    assert not det.is_airborne


def test_hysteresis_band_cannot_latch_airborne():
    """Hovering in the (-6, -4] band with no free-fall vote must land within
    the bound instead of holding AIRBORNE (and every shift) indefinitely."""
    det = AirtimeDetector()
    air = make_telemetry(speed_ms=200 / 3.6, accel_y=-12.5, **ALL_UNLOADED)
    now = 0.0
    for _ in range(5):
        now += DT
        det.update(air, now)
    assert det.is_airborne
    band = make_telemetry(speed_ms=200 / 3.6, accel_y=-5.0, **ALL_UNLOADED)
    landed = []
    for _ in range(40):  # 0.64 s
        now += DT
        landed.append(det.update(band, now).just_landed)
    assert not det.is_airborne
    assert sum(landed) == 1


def test_landing_reports_flight_duration():
    det = AirtimeDetector()
    air = make_telemetry(speed_ms=200 / 3.6, accel_y=-12.5, **ALL_UNLOADED)
    now = 0.0
    for _ in range(30):  # ~0.48 s of flight
        now += DT
        det.update(air, now)
    ground = make_telemetry(speed_ms=200 / 3.6, accel_y=40.0, **LOADED)
    states = []
    for _ in range(3):
        now += DT
        states.append(det.update(ground, now))
    landing = [s for s in states if s.just_landed]
    assert len(landing) == 1
    assert 0.40 <= landing[0].flight_s <= 0.55


# ---------------------------------------------------------------------------
# TCU: rolling terrain at the limiter
# ---------------------------------------------------------------------------


def test_grounded_undulation_does_not_freeze_due_upshift(make_logic, out, clock):
    """The reported symptom: WOT, RPM past the upshift point, accel_y dipping
    to free-fall levels on loaded suspension. The upshift must go out as on
    flat road."""
    tcu = _make(make_logic)
    rpm = 0.96
    td = _frame(_coupled_speed(rpm), rpm, accel_y=-8.5, **LOADED)
    for _ in range(4):
        _step(tcu, out, clock, td)
    assert _ups(out), f"state={tcu._tcu_state}/{tcu._tcu_state_sub}"
    assert not tcu._airtime.is_airborne


def test_chained_crests_release_due_upshift_within_bound(make_logic, out, clock):
    """Real crests (two wheels unloaded) that keep re-arming the unweighted
    hold may delay a due upshift, but only by the bounded deferral."""
    tcu = _make(make_logic)
    rpm = 0.96
    crest = _frame(_coupled_speed(rpm), rpm, accel_y=-3.8, **FRONT_UNLOADED)
    start = clock.now
    for _ in range(int(1.5 / DT)):
        _step(tcu, out, clock, crest)
        if _ups(out):
            break
    ups = _ups(out)
    assert ups, f"upshift never released; state={tcu._tcu_state}/{tcu._tcu_state_sub}"
    delay = ups[0] - start
    assert (
        TCULogic.TRANSIENT_UPSHIFT_DEFER_MAX_S
        <= delay
        <= (TCULogic.TRANSIENT_UPSHIFT_DEFER_MAX_S + 0.05)
    ), delay
    assert len(ups) == 1


def test_crest_hold_never_upshifts_on_decoupled_rpm(make_logic, out, clock):
    """When RPM no longer matches road speed (driven wheels unloaded and
    spinning up) the hold is doing its job — no upshift, however long."""
    tcu = _make(make_logic)
    speed = _coupled_speed(0.80)  # road speed says 80 %
    spinning = _frame(speed, 0.97, accel_y=-3.8, **FRONT_UNLOADED)
    for _ in range(int(1.0 / DT)):
        _step(tcu, out, clock, spinning)
    assert _ups(out) == []


def test_true_flight_still_holds_every_shift(make_logic, out, clock):
    tcu = _make(make_logic)
    rpm = 0.97
    air = _frame(_coupled_speed(rpm), rpm, accel_y=-12.5, **ALL_UNLOADED)
    for _ in range(int(0.8 / DT)):
        _step(tcu, out, clock, air)
    assert tcu._airtime.is_airborne
    assert out.shifts == []


def test_short_hop_does_not_arm_landing_hold(make_logic, out, clock):
    tcu = _make(make_logic)
    rpm = 0.90
    speed = _coupled_speed(rpm)
    hop = _frame(speed, rpm, accel_y=-12.5, **ALL_UNLOADED)
    for _ in range(6):  # ~0.1 s: three frames to engage, a short arc
        _step(tcu, out, clock, hop)
    assert tcu._airtime.is_airborne
    ground = _frame(speed, rpm, accel_y=0.0, **LOADED)
    for _ in range(3):
        _step(tcu, out, clock, ground)
    assert not tcu._airtime.is_airborne
    assert tcu._landing_upshift_hold_until <= clock.now
    assert tcu._airtime_state != "LANDING"


def test_landing_hold_after_real_jump_is_bounded(make_logic, out, clock):
    """A real jump still arms the landing hold, but a due upshift on
    touchdown is released within the bounded deferral, not after the full
    landing window plus whatever the next undulation adds."""
    tcu = _make(make_logic)
    rpm = 0.96
    speed = _coupled_speed(rpm)
    air = _frame(speed, rpm, accel_y=-12.5, **ALL_UNLOADED)
    for _ in range(int(0.5 / DT)):
        _step(tcu, out, clock, air)
    assert tcu._airtime.is_airborne and out.shifts == []
    touchdown = clock.now
    ground = _frame(speed, rpm, accel_y=0.0, **LOADED)
    for _ in range(int(1.0 / DT)):
        _step(tcu, out, clock, ground)
        if _ups(out):
            break
    ups = _ups(out)
    assert ups
    assert ups[0] - touchdown <= TCULogic.TRANSIENT_UPSHIFT_DEFER_MAX_S + 0.10
    assert ups[0] - touchdown >= TCULogic.TRANSIENT_UPSHIFT_DEFER_MAX_S - 0.05


def test_landing_hold_does_not_fire_below_upshift_point(make_logic, out, clock):
    """Bounding the hold must not create upshifts: below the target RPM the
    car stays in gear after touchdown."""
    tcu = _make(make_logic)
    rpm = 0.70
    speed = _coupled_speed(rpm)
    air = _frame(speed, rpm, accel_y=-12.5, **ALL_UNLOADED)
    for _ in range(int(0.5 / DT)):
        _step(tcu, out, clock, air)
    ground = _frame(speed, rpm, accel_y=0.0, **LOADED)
    for _ in range(int(1.5 / DT)):
        _step(tcu, out, clock, ground)
    assert _ups(out) == []


def test_flat_road_upshift_timing_unchanged(make_logic, out, clock):
    """No hold active: the deferral machinery must not delay anything."""
    tcu = _make(make_logic)
    rpm = 0.96
    td = _frame(_coupled_speed(rpm), rpm, accel_y=0.0, **LOADED)
    _step(tcu, out, clock, td)
    assert len(_ups(out)) == 1


# ---------------------------------------------------------------------------
# Pending acknowledgement
# ---------------------------------------------------------------------------


def test_pending_upshift_lock_is_bounded_while_game_reports_shifting(make_logic, out, clock):
    tcu = _make(make_logic)
    rpm = 0.96
    speed = _coupled_speed(rpm)
    _step(tcu, out, clock, _frame(speed, rpm, accel_y=0.0, **LOADED))
    assert tcu._pending_upshift_from == 4
    sent = clock.now
    shifting = _frame(speed, rpm, gear=11, is_shifting=True, accel_y=0.0, **LOADED)
    while clock.now - sent < TCULogic.PENDING_MAX_WAIT_S + 0.1:
        _step(tcu, out, clock, shifting)
    assert tcu._pending_upshift_from is None


# ---------------------------------------------------------------------------
# Replay of the reported session
# ---------------------------------------------------------------------------

ROUGH_ROAD_LOG = REPO_ROOT / "logs" / "tcu_replay_20261219_113633.bin.gz"


def _idle_on_limiter(log_path: Path, mode: str, monkeypatch, tmp_path):
    """Longest time the TCU sat at WOT above its own upshift point without
    having asked for that upshift yet. Open-loop replay: once asked, the
    recorded game cannot react, so later time is not attributed to the TCU."""
    clock = {"now": 0.0}
    monkeypatch.setattr(tcu_module.time, "time", lambda: clock["now"])
    out = FakeOutput()
    cfg = ConfigStore(path=str(tmp_path / "cfg.json"))
    cfg.set("feat_airtime_lock", True)
    tcu = TCULogic(out, ProfileStore(path=str(tmp_path / "prof.json")), cfg, TelemetryLogger())
    tcu.set_mode(mode)
    cmds: list[tuple[float, int, int, str]] = []
    out.shift_to = lambda f, t: cmds.append((clock["now"], f, t, tcu._tcu_state))
    worst = 0.0
    since = None
    gear, asked = None, False
    airborne_shifts = 0
    for rel_ms, raw in iter_replay_records(log_path):
        td = parse_fh6_packet(raw)
        if td is None:
            continue
        clock["now"] = now = rel_ms / 1000.0
        n0 = len(cmds)
        tcu.process(td)
        if tcu._airtime.is_airborne:
            airborne_shifts += len(cmds) - n0
        if td.gear != gear:
            gear, asked = td.gear, False
        if any(t > f and f == td.gear for _, f, t, _ in cmds[n0:]):
            asked = True
        at_limit = (
            1 <= td.gear <= 9
            and not td.is_shifting
            and td.throttle >= 0.9
            and td.speed_kmh > 20
            and td.rpm_pct >= tcu._effective_upshift_pct(td, 0.03) + 0.005
        )
        if at_limit and not asked:
            since = now if since is None else since
            worst = max(worst, now - since)
        else:
            since = None
    return worst, airborne_shifts, cmds


@pytest.mark.skipif(not ROUGH_ROAD_LOG.is_file(), reason="rough-road replay not in logs/")
def test_rough_road_replay_never_parks_on_the_limiter(monkeypatch, tmp_path):
    worst, airborne_shifts, cmds = _idle_on_limiter(ROUGH_ROAD_LOG, "RACE", monkeypatch, tmp_path)
    assert worst <= TCULogic.TRANSIENT_UPSHIFT_DEFER_MAX_S, worst
    assert airborne_shifts == 0
    # No hunting: an upshift must not be reverted by a non-brake downshift
    # within 1 s. (Driver-braking downshifts after a limiter upshift are the
    # driver's input, not the TCU undoing itself.)
    flips = sum(
        1
        for (t0, f0, g0, _), (t1, f1, g1, s1) in zip(cmds, cmds[1:], strict=False)
        if t1 - t0 < 1.0 and g0 > f0 and g1 < f1 and "BRAKE" not in s1
    )
    assert flips == 0, cmds
