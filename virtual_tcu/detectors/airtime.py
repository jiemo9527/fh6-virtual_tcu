from dataclasses import dataclass

from virtual_tcu.telemetry.model import Telemetry


@dataclass(frozen=True)
class AirState:
    """Per-frame airtime result. ``airborne`` is the steady state; the two
    edge flags fire exactly once so the caller can run takeoff / landing
    hooks without tracking previous state itself.

    ``flight_s`` is the measured duration of the flight that just ended (only
    set on the ``just_landed`` frame) so callers can scale landing handling
    to the size of the jump."""

    airborne: bool
    airborne_started: bool
    just_landed: bool
    flight_s: float = 0.0


class AirtimeDetector:
    """Detects the car leaving the ground and the moment it lands again.

    Two independent signals are fused:

    * vertical proper-acceleration (``accel_y``): grounded driving sits near
      0, sustained free-fall reads ~-12.5 for the whole arc and a landing
      spikes sharply positive (seen up to +195);
    * normalized suspension travel per wheel: a wheel carrying load is
      compressed, a wheel in the air hangs at full extension (~0).

    ``accel_y`` alone cannot tell a crest, or the transition into a downhill
    grade, from flight: at 230 km/h over rolling tarmac it dips to -7..-16
    while every wheel is still compressed. In the 2026-12-19 replay 1165 of
    the 1188 frames the accel-only detector called AIRBORNE/UNWEIGHTED had all
    four wheels loaded and not a single frame had all four unloaded. Each
    false flight froze every shift decision and then armed a landing hold,
    so a run of undulations kept the engine pinned on the limiter. A wheel
    that is compressed is on the ground, whatever ``accel_y`` says.

    Wheel slip is **not** used: in real logs it frequently reads 0 even mid-
    air. ``vel_y`` is not used either — it flips sign across the arc.

    When a frame carries no suspension data (all four channels exactly 0,
    e.g. hand-built frames) every wheel counts as unloaded and detection
    degrades to the ``accel_y``-only behaviour.
    """

    FREEFALL_G = -6.0  # accel_y below this = free-fall vote
    GROUND_G = -4.0  # accel_y above this = ground vote
    # A wheel with at least this much normalized travel is carrying load.
    LOADED_SUSP = 0.05
    # Flight allows one wheel brushing the ground (a car tipping off a kerb),
    # but not two.
    MAX_LOADED_WHEELS_AIRBORNE = 1
    # Two loaded wheels put the drivetrain back in contact with the road.
    MIN_LOADED_WHEELS_GROUNDED = 2
    # A crest only counts as "unweighted" when at least two wheels actually
    # hang near full extension — a mere accel_y dip over a compressed
    # suspension is ordinary road undulation.
    MIN_UNLOADED_WHEELS_UNWEIGHTED = 2
    UNWEIGHTED_G = -3.0
    MIN_SPEED_FOR_AIRBORNE = 15.0
    FRAMES_TO_ENGAGE = 3
    FRAMES_TO_DISENGAGE = 2
    # accel_y hovering between FREEFALL_G and GROUND_G advances neither vote.
    # That hysteresis prevents flapping, but without a bound it could latch
    # AIRBORNE (and freeze every shift) for as long as the signal sits there.
    # A real flight reads free-fall continuously, so a gap this long is not
    # flight any more.
    NOT_FALLING_RELEASE_S = 0.20
    LANDING_WINDOW_S = 0.75
    UNWEIGHTED_HOLD_S = 0.25
    # A crest hold is meant for a brief suspension unload. A sustained
    # downhill grade can keep accel_y below UNWEIGHTED_G for many seconds —
    # renewing the hold there would freeze every automatic shift exactly when
    # descent recovery is needed, so bound the continuous hold.
    UNWEIGHTED_MAX_CONTINUOUS_S = 1.0

    def __init__(self):
        self._air_streak = 0
        self._ground_streak = 0
        self._is_airborne = False
        self._airborne_since = 0.0
        self._last_falling = 0.0
        self._landing_until = 0.0
        self._unweighted_until = 0.0
        self._unweighted_since = 0.0
        self._is_unweighted = False

    @classmethod
    def loaded_wheels(cls, td: Telemetry) -> int:
        return sum(
            1 for s in (td.susp_fl, td.susp_fr, td.susp_rl, td.susp_rr) if s >= cls.LOADED_SUSP
        )

    def update(self, td: Telemetry, now: float) -> AirState:
        fast_enough = td.speed_kmh > self.MIN_SPEED_FOR_AIRBORNE
        loaded = self.loaded_wheels(td)
        falling = (
            td.accel_y < self.FREEFALL_G
            and fast_enough
            and loaded <= self.MAX_LOADED_WHEELS_AIRBORNE
        )
        unweighted = (
            td.accel_y < self.UNWEIGHTED_G
            and fast_enough
            and (4 - loaded) >= self.MIN_UNLOADED_WHEELS_UNWEIGHTED
        )
        if unweighted:
            self._unweighted_until = now + self.UNWEIGHTED_HOLD_S
        held = unweighted or now < self._unweighted_until
        if held:
            if self._unweighted_since == 0.0:
                self._unweighted_since = now
            elif (now - self._unweighted_since) > self.UNWEIGHTED_MAX_CONTINUOUS_S:
                # Edge-bounded: a hold that keeps renewing is a grade, not a
                # crest. Stay released until the raw signal actually clears.
                held = False
        else:
            self._unweighted_since = 0.0
        self._is_unweighted = held

        if falling:
            self._last_falling = now
        # Hysteresis band (-6 .. -4) on accel_y alone advances neither vote,
        # so a value hovering near the threshold can't flap the state — but
        # loaded suspension or a sustained absence of free-fall still lands.
        grounded = (
            td.accel_y > self.GROUND_G
            or loaded >= self.MIN_LOADED_WHEELS_GROUNDED
            or (self._is_airborne and now - self._last_falling >= self.NOT_FALLING_RELEASE_S)
        )

        airborne_started = False
        just_landed = False
        flight_s = 0.0

        if not self._is_airborne:
            self._air_streak = self._air_streak + 1 if falling else 0
            if self._air_streak >= self.FRAMES_TO_ENGAGE:
                self._is_airborne = True
                self._ground_streak = 0
                self._airborne_since = now
                airborne_started = True
        else:
            # The positive landing-impact spike is well above GROUND_G, so it
            # counts as a ground vote and triggers the landing edge promptly.
            self._ground_streak = self._ground_streak + 1 if grounded else 0
            if self._ground_streak >= self.FRAMES_TO_DISENGAGE:
                self._is_airborne = False
                self._air_streak = 0
                self._landing_until = now + self.LANDING_WINDOW_S
                flight_s = max(0.0, now - self._airborne_since)
                just_landed = True

        return AirState(
            airborne=self._is_airborne,
            airborne_started=airborne_started,
            just_landed=just_landed,
            flight_s=flight_s,
        )

    @property
    def is_airborne(self) -> bool:
        return self._is_airborne

    @property
    def is_unweighted(self) -> bool:
        """Whether suspension load is too low for a reliable shift decision."""
        return self._is_unweighted

    @property
    def landing_until(self) -> float:
        return self._landing_until
