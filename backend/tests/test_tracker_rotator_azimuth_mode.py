# Copyright (c) 2025 Efstratios Goudelis

import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orbits import CentralBody, build_satellite_ephemeris_payload, get_propagation_input
from tracker.rotatorhandler import RotatorHandler
from tracking.passes import calculate_next_events
from tracking.satellite import get_satellite_az_el_from_propagation


class _Queue:
    def __init__(self):
        self.items = []

    def put(self, item):
        self.items.append(item)


class _DummyTracker:
    def __init__(self, azimuth_mode: str):
        self.rotator_controller = object()
        self.current_rotator_state = "tracking"
        self.input_tracking_state = {"rotator_state": "tracking"}
        self.rotator_details = {"azimuth_mode": azimuth_mode}
        self.rotator_data = {
            "outofbounds": False,
            "minelevation": False,
            "az": 0.0,
            "el": 0.0,
            "slewing": False,
            "error": False,
        }
        if azimuth_mode == "-180_180":
            self.azimuth_limits = (-180, 180)
        elif azimuth_mode == "0_450":
            self.azimuth_limits = (0, 450)
        else:
            self.azimuth_limits = (0, 360)
        self.elevation_limits = (0, 90)
        self.rotator_command_state = {
            "in_flight": False,
            "target_az": None,
            "target_el": None,
            "last_command_ts": 0.0,
            "settle_hits": 0,
            "overlap_lane": None,
            "overlap_plan_signature": None,
            "overlap_plan_lane": None,
            "overlap_plan_pass_end": None,
            "overlap_plan_retry_at": 0.0,
        }
        self.nudge_offset = {"az": 0, "el": 0}
        self.manual_rotator_target = None
        self.az_tolerance = 2.0
        self.el_tolerance = 2.0
        self.rotator_retarget_threshold_deg = 2.0
        self.rotator_command_refresh_sec = 6.0
        self.rotator_settle_hits_required = 2
        self.queue_out = _Queue()


_PLAN_SATELLITE = {
    "norad_id": 12345,
    "tle1": "1 12345U 00000A",
    "tle2": "2 12345  90.0000",
}


def _upcoming_north_crossing_pass(**changes):
    """A whole forecast pass, 40 minutes ahead, that rises at 50 and sets at 355."""
    now = datetime.now(timezone.utc)
    return {
        "event_start": (now + timedelta(minutes=40)).isoformat(),
        "event_end": (now + timedelta(minutes=52)).isoformat(),
        "crosses_north": True,
        "start_azimuth": 50.0,
        "peak_azimuth": 20.0,
        "end_azimuth": 355.0,
        **changes,
    }


class _RealPass:
    """A pass of an illustrative orbit over one station, with its true rise and set."""

    def __init__(self, tle, station, aos, los, seconds_per_tick=10):
        self.satellite = {
            "norad_id": int(tle[0][2:7]),
            "name": "test",
            "tle1": tle[0],
            "tle2": tle[1],
        }
        self.station = {"lat": station[0], "lon": station[1]}
        self.aos = datetime.fromisoformat(aos).replace(tzinfo=timezone.utc)
        self.los = datetime.fromisoformat(los).replace(tzinfo=timezone.utc)
        self.seconds_per_tick = seconds_per_tick


_SUN_SYNCHRONOUS = (
    "1 33591U 09005A   23109.12345678  .00000123  00000-0  12345-3 0  9998",
    "2 33591  99.1234  12.3456 0012345  12.3456 347.7654 14.12345678123456",
)
_MEDIUM_ORBIT = (
    "1 90005U 20001A   23109.00000000  .00000000  00000+0  00000+0 0  9990",
    "2 90005  64.8000 200.0000 0010000  60.0000 120.0000  2.13103000    17",
)
# Rises at 82 degrees and moves anticlockwise through north to set at 355. A 0_450
# mount has to start near 441, or it runs into 0 and turns a full circle mid-pass.
# Forty minutes before AOS the satellite is at 178, 75 degrees below the horizon.
_NORTH_CROSSING_PASS = _RealPass(
    _SUN_SYNCHRONOUS, (52.0, 13.0), "2023-04-19T06:35:23", "2023-04-19T06:45:58"
)
# Rises at 19 degrees and moves clockwise to set at 179.
_CLOCKWISE_PASS = _RealPass(
    _SUN_SYNCHRONOUS, (52.0, 13.0), "2023-04-19T22:08:29", "2023-04-19T22:24:05"
)
# Rises at 13 degrees, peaks at 88 and turns 181 degrees anticlockwise to set at 192.
_OVERHEAD_PASS = _RealPass(
    _SUN_SYNCHRONOUS, (-20.0, 30.0), "2023-04-28T20:42:30", "2023-04-28T20:58:22", 2
)
# Up for 2 h 39 min. Rises at 58 degrees and passes north after 2 h 11 min to set at 351.
_LONG_PASS = _RealPass(
    _MEDIUM_ORBIT, (52.0, 13.0), "2023-04-20T16:30:25", "2023-04-20T19:09:43", 60
)


async def _follow_pass(monkeypatch, real_pass, minutes_before_aos):
    """Run the handler through one real pass the way the tracker loop does.

    The tracker starts the given time before AOS. It plans on every tick with the
    real pass forecast and sends commands only while the satellite is up. The
    mount arrives at once. Returns the tracker, the commanded azimuths and, for
    each forecast, when it ran and how many hours it covered.
    """
    clock = {"now": real_pass.aos - timedelta(minutes=minutes_before_aos)}

    class _Datetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock["now"].astimezone(tz)

    forecasts = []

    def _forecast(**kwargs):
        forecasts.append((clock["now"], kwargs["hours"]))
        return calculate_next_events(**kwargs)

    # One clock for the handler and for the forecast, which starts at Skyfield's now.
    monkeypatch.setattr("tracker.rotatorhandler.datetime", _Datetime)
    monkeypatch.setattr(
        "tracker.rotatorhandler.time",
        SimpleNamespace(time=lambda: clock["now"].timestamp(), monotonic=time.monotonic),
    )
    monkeypatch.setattr(
        "skyfield.timelib.Timescale.now", lambda timescale: timescale.from_datetime(clock["now"])
    )
    monkeypatch.setattr("tracker.rotatorhandler.calculate_next_events", _forecast)

    satellite = build_satellite_ephemeris_payload(
        real_pass.satellite, central_body=CentralBody.EARTH
    )
    propagation = get_propagation_input(satellite, central_body=CentralBody.EARTH)
    tracker = _DummyTracker("0_450")
    tracker.current_norad_id = satellite["norad_id"]
    handler = RotatorHandler(tracker)
    azimuths = []

    async def _capture_issue(target_az, target_el):
        azimuths.append(target_az)
        tracker.rotator_data.update(az=target_az, el=target_el)

    handler._issue_rotator_command = _capture_issue
    while clock["now"] < real_pass.los:
        az, el = get_satellite_az_el_from_propagation(
            real_pass.station["lat"], real_pass.station["lon"], propagation, clock["now"]
        )
        skypoint = (float(az), float(el))
        handler.plan_overlap_lane(satellite, real_pass.station, skypoint)
        if skypoint[1] > 0.0:
            await handler.control_rotator_position(skypoint)
        waiting = clock["now"] + timedelta(seconds=60) <= real_pass.aos
        clock["now"] += timedelta(seconds=60 if waiting else real_pass.seconds_per_tick)
    return tracker, azimuths, forecasts


def _largest_step(azimuths):
    return max(abs(after - before) for before, after in zip(azimuths, azimuths[1:]))


@pytest.mark.asyncio
async def test_tracking_command_uses_negative_azimuth_when_mode_is_negative_range():
    tracker = _DummyTracker("-180_180")
    handler = RotatorHandler(tracker)
    sent = []

    async def _capture_issue(target_az, target_el):
        sent.append((target_az, target_el))

    handler._issue_rotator_command = _capture_issue

    await handler.control_rotator_position((270.0, 45.0))

    assert sent == [(-90.0, 45.0)]


@pytest.mark.asyncio
async def test_tracking_command_stays_0_to_360_in_default_mode():
    tracker = _DummyTracker("0_360")
    handler = RotatorHandler(tracker)
    sent = []

    async def _capture_issue(target_az, target_el):
        sent.append((target_az, target_el))

    handler._issue_rotator_command = _capture_issue

    await handler.control_rotator_position((270.0, 45.0))

    assert sent == [(270.0, 45.0)]


@pytest.mark.asyncio
async def test_manual_command_moves_to_the_exact_requested_position():
    tracker = _DummyTracker("0_360")
    tracker.current_rotator_state = "stopped"
    tracker.nudge_offset = {"az": 2, "el": 0}
    tracker.manual_rotator_target = {"az": 123.4, "el": 45.6}
    handler = RotatorHandler(tracker)
    sent = []

    async def _capture_issue(target_az, target_el):
        sent.append((target_az, target_el))

    handler._issue_rotator_command = _capture_issue

    await handler.control_rotator_position((0.0, 0.0))

    assert sent == [(123.4, 45.6)]
    assert tracker.manual_rotator_target is None
    assert tracker.nudge_offset == {"az": 0, "el": 0}


@pytest.mark.asyncio
async def test_manual_stop_cancels_a_queued_replacement_target_before_stopping():
    tracker = _DummyTracker("0_360")
    tracker.current_rotator_state = "stopped"
    tracker.manual_rotator_target = {"az": 123.4, "el": 45.6}
    tracker.nudge_offset = {"az": 2, "el": 2}
    tracker.manual_rotator_stop_requested = True
    stopped = []

    class _Controller:
        async def stop(self):
            stopped.append(True)
            return True

    tracker.rotator_controller = _Controller()
    tracker.rotator_command_state.update(
        {
            "in_flight": True,
            "target_az": 120.0,
            "target_el": 45.0,
        }
    )
    handler = RotatorHandler(tracker)

    await handler.control_rotator_position((0.0, 0.0))

    assert stopped == [True]
    assert tracker.manual_rotator_target is None
    assert tracker.nudge_offset == {"az": 0, "el": 0}
    assert tracker.rotator_command_state["in_flight"] is False
    assert tracker.rotator_data["slewing"] is False
    assert tracker.rotator_data["stopped"] is False
    assert tracker.rotator_data["motion_unconfirmed"] is True
    assert len(tracker.queue_out.items) == 1


@pytest.mark.asyncio
async def test_manual_move_reports_slewing_until_live_position_reaches_target():
    tracker = _DummyTracker("0_360")
    tracker.current_rotator_state = "stopped"
    tracker.rotator_command_state.update(
        {
            "in_flight": True,
            "target_az": 120.0,
            "target_el": 45.0,
        }
    )
    handler = RotatorHandler(tracker)

    await handler.control_rotator_position((0.0, 0.0))

    assert tracker.rotator_data["slewing"] is True
    assert tracker.rotator_command_state["in_flight"] is True

    tracker.rotator_data.update({"az": 120.0, "el": 45.0})
    await handler.control_rotator_position((0.0, 0.0))

    assert tracker.rotator_data["slewing"] is False
    assert tracker.rotator_data["stopped"] is True
    assert tracker.rotator_command_state["in_flight"] is False


@pytest.mark.asyncio
async def test_manual_command_is_discarded_when_tracking_has_started():
    tracker = _DummyTracker("0_360")
    tracker.manual_rotator_target = {"az": 123.4, "el": 45.6}
    handler = RotatorHandler(tracker)
    sent = []

    async def _capture_issue(target_az, target_el):
        sent.append((target_az, target_el))

    handler._issue_rotator_command = _capture_issue

    await handler.control_rotator_position((90.0, 45.0))

    assert sent == [(90.0, 45.0)]
    assert tracker.manual_rotator_target is None


@pytest.mark.asyncio
async def test_manual_command_for_overlap_rotators_is_limited_to_360_degrees():
    tracker = _DummyTracker("0_450")
    tracker.current_rotator_state = "stopped"
    tracker.manual_rotator_target = {"az": 120.0, "el": 45.0}
    handler = RotatorHandler(tracker)
    sent = []

    async def _capture_issue(target_az, target_el):
        sent.append((target_az, target_el))

    handler._issue_rotator_command = _capture_issue

    await handler.control_rotator_position((0.0, 0.0))

    assert sent == [(120.0, 45.0)]
    assert tracker.manual_rotator_target is None


@pytest.mark.asyncio
async def test_manual_command_rejects_overlap_lane_for_overlap_rotators():
    tracker = _DummyTracker("0_450")
    tracker.current_rotator_state = "stopped"
    tracker.manual_rotator_target = {"az": 361.0, "el": 45.0}
    handler = RotatorHandler(tracker)
    sent = []

    async def _capture_issue(target_az, target_el):
        sent.append((target_az, target_el))

    handler._issue_rotator_command = _capture_issue

    await handler.control_rotator_position((0.0, 0.0))

    assert sent == []
    assert tracker.manual_rotator_target is None


@pytest.mark.asyncio
async def test_manual_command_is_discarded_when_rotator_is_parked():
    tracker = _DummyTracker("0_360")
    tracker.current_rotator_state = "parked"
    tracker.manual_rotator_target = {"az": 120.0, "el": 45.0}
    handler = RotatorHandler(tracker)
    sent = []

    async def _capture_issue(target_az, target_el):
        sent.append((target_az, target_el))

    handler._issue_rotator_command = _capture_issue

    await handler.control_rotator_position((0.0, 0.0))

    assert sent == []
    assert tracker.manual_rotator_target is None


@pytest.mark.asyncio
async def test_tracking_command_uses_overlap_candidate_when_mode_is_0_450():
    tracker = _DummyTracker("0_450")
    tracker.rotator_data["az"] = 430.0
    handler = RotatorHandler(tracker)
    sent = []

    async def _capture_issue(target_az, target_el):
        sent.append((target_az, target_el))

    handler._issue_rotator_command = _capture_issue

    await handler.control_rotator_position((20.0, 45.0))

    assert sent == [(380.0, 45.0)]


@pytest.mark.asyncio
async def test_overlap_mode_does_not_switch_to_high_lane_mid_pass():
    tracker = _DummyTracker("0_450")
    tracker.rotator_data["az"] = 42.0
    handler = RotatorHandler(tracker)
    sent = []

    async def _capture_issue(target_az, target_el):
        sent.append((target_az, target_el))

    handler._issue_rotator_command = _capture_issue

    # This is the issue #30 video path. A late switch to +360 would cost a
    # nearly full rotation, so live samples must remain on the low lane.
    await handler.control_rotator_position((50.0, 45.0))
    await handler.control_rotator_position((45.0, 45.0))
    await handler.control_rotator_position((40.0, 45.0))

    assert sent == [(50.0, 45.0), (45.0, 45.0), (40.0, 45.0)]
    assert tracker.rotator_command_state.get("overlap_lane") is None


@pytest.mark.asyncio
async def test_overlap_mode_prepositions_high_lane_before_decreasing_north_crossing(monkeypatch):
    tracker = _DummyTracker("0_450")
    tracker.current_norad_id = 12345
    tracker.rotator_data["az"] = 42.0
    handler = RotatorHandler(tracker)
    sent = []

    async def _capture_issue(target_az, target_el):
        sent.append((target_az, target_el))

    handler._issue_rotator_command = _capture_issue
    monkeypatch.setattr(
        "tracker.rotatorhandler.calculate_next_events",
        lambda **kwargs: {"success": True, "data": [_upcoming_north_crossing_pass()]},
    )
    # The plan is made while the satellite is still below the horizon on the far
    # side of the Earth. Where the pass rises decides the lane, not that bearing.
    handler.plan_overlap_lane(_PLAN_SATELLITE, {"lat": 52.0, "lon": 13.0}, (190.0, -60.0))

    await handler.control_rotator_position((50.0, 5.0))
    await handler.control_rotator_position((40.0, 5.0))

    assert sent == [(410.0, 5.0), (400.0, 5.0)]
    assert tracker.rotator_command_state["overlap_lane"] == 1


def test_overlap_mode_does_not_plan_high_lane_when_preposition_is_impossible():
    tracker = _DummyTracker("0_450")
    handler = RotatorHandler(tracker)

    handler._plan_overlap_lane_for_pass(
        {
            "crosses_north": True,
            "start_azimuth": 132.0,
            "end_azimuth": 355.0,
        },
        current_bearing_az=132.0,
        current_elevation=5.0,
    )

    # 132° has no equivalent position in a 0–450° range (492° is invalid).
    assert tracker.rotator_command_state["overlap_lane"] is None


def test_overlap_mode_plans_once_from_the_predicted_pass(monkeypatch):
    tracker = _DummyTracker("0_450")
    tracker.current_norad_id = 12345
    handler = RotatorHandler(tracker)
    calls = []

    def _predicted_passes(**kwargs):
        calls.append(kwargs)
        return {"success": True, "data": [_upcoming_north_crossing_pass()]}

    monkeypatch.setattr("tracker.rotatorhandler.calculate_next_events", _predicted_passes)

    # Both calls come before AOS, with the satellite below the horizon elsewhere.
    handler.plan_overlap_lane(_PLAN_SATELLITE, {"lat": 52.0, "lon": 13.0}, (190.0, -60.0))
    handler.plan_overlap_lane(_PLAN_SATELLITE, {"lat": 52.0, "lon": 13.0}, (200.0, -58.0))

    assert len(calls) == 1
    assert tracker.rotator_command_state["overlap_lane"] == 1
    assert tracker.rotator_command_state["overlap_plan_lane"] == 1


def test_overlap_mode_replans_when_tle_changes(monkeypatch):
    tracker = _DummyTracker("0_450")
    tracker.current_norad_id = 12345
    handler = RotatorHandler(tracker)
    calls = []
    now = datetime.now(timezone.utc)

    def _predicted_passes(**kwargs):
        calls.append(kwargs)
        return {
            "success": True,
            "data": [
                {
                    "event_start": (now - timedelta(minutes=1)).isoformat(),
                    "event_end": (now + timedelta(minutes=4)).isoformat(),
                    "crosses_north": False,
                    "start_azimuth": 50.0,
                    "end_azimuth": 355.0,
                }
            ],
        }

    monkeypatch.setattr("tracker.rotatorhandler.calculate_next_events", _predicted_passes)

    initial_satellite = {
        "norad_id": 12345,
        "tle1": "1 12345U 00000A",
        "tle2": "2 12345  90.0000",
    }
    updated_satellite = {**initial_satellite, "tle1": "1 12345U 00000B"}

    handler.plan_overlap_lane(initial_satellite, {"lat": 52.0, "lon": 13.0}, (50.0, 5.0))
    handler.plan_overlap_lane(updated_satellite, {"lat": 52.0, "lon": 13.0}, (50.0, 5.0))

    assert len(calls) == 2


def test_overlap_mode_plans_omm_only_pass_and_replans_on_element_change(monkeypatch):
    tracker = _DummyTracker("0_450")
    tracker.current_norad_id = 100000
    handler = RotatorHandler(tracker)
    calls = []
    now = datetime.now(timezone.utc)

    def _predicted_passes(**kwargs):
        calls.append(kwargs)
        return {
            "success": True,
            "data": [
                {
                    "event_start": (now - timedelta(minutes=1)).isoformat(),
                    "event_end": (now + timedelta(minutes=4)).isoformat(),
                    "crosses_north": True,
                    "start_azimuth": 50.0,
                    "peak_azimuth": 20.0,
                    "end_azimuth": 355.0,
                }
            ],
        }

    monkeypatch.setattr("tracker.rotatorhandler.calculate_next_events", _predicted_passes)
    satellite = {
        "norad_id": 100000,
        "orbit_format": "omm",
        "orbit_payload": {"EPOCH": "2026-10-23T00:00:00", "INCLINATION": "51.6"},
    }
    location = {"lat": 52.0, "lon": 13.0}

    handler.plan_overlap_lane(satellite, location, (50.0, 5.0))
    handler.plan_overlap_lane(satellite, location, (50.0, 5.0))
    assert len(calls) == 1
    assert calls[0]["satellite_data"] == satellite
    assert tracker.rotator_command_state["overlap_lane"] == 1

    changed = {**satellite, "orbit_payload": {**satellite["orbit_payload"], "INCLINATION": "52.0"}}
    handler.plan_overlap_lane(changed, location, (50.0, 5.0))
    assert len(calls) == 2


def test_overlap_mode_throttles_retry_when_no_pass_is_forecast(monkeypatch):
    tracker = _DummyTracker("0_450")
    tracker.current_norad_id = 12345
    handler = RotatorHandler(tracker)
    calls = []

    def _predicted_passes(**kwargs):
        calls.append(kwargs)
        return {"success": True, "data": []}

    monkeypatch.setattr("tracker.rotatorhandler.calculate_next_events", _predicted_passes)
    satellite = {
        "norad_id": 12345,
        "tle1": "1 12345U 00000A",
        "tle2": "2 12345  90.0000",
    }

    handler.plan_overlap_lane(satellite, {"lat": 52.0, "lon": 13.0}, (50.0, 5.0))
    handler.plan_overlap_lane(satellite, {"lat": 52.0, "lon": 13.0}, (50.0, 5.0))

    assert len(calls) == 1
    assert tracker.rotator_command_state["overlap_plan_retry_at"] > time.time()


def test_overlap_mode_retains_plan_across_rotator_state_transition(monkeypatch):
    tracker = _DummyTracker("0_450")
    tracker.current_norad_id = 12345
    handler = RotatorHandler(tracker)
    calls = []
    now = datetime.now(timezone.utc)

    def _predicted_passes(**kwargs):
        calls.append(kwargs)
        return {
            "success": True,
            "data": [
                {
                    "event_start": (now - timedelta(minutes=1)).isoformat(),
                    "event_end": (now + timedelta(minutes=4)).isoformat(),
                    "crosses_north": True,
                    "start_azimuth": 50.0,
                    "peak_azimuth": 20.0,
                    "end_azimuth": 355.0,
                }
            ],
        }

    monkeypatch.setattr("tracker.rotatorhandler.calculate_next_events", _predicted_passes)
    satellite = {
        "norad_id": 12345,
        "tle1": "1 12345U 00000A",
        "tle2": "2 12345  90.0000",
    }

    handler.plan_overlap_lane(satellite, {"lat": 52.0, "lon": 13.0}, (50.0, 5.0))
    handler._clear_overlap_lane_state()
    handler.plan_overlap_lane(satellite, {"lat": 52.0, "lon": 13.0}, (50.0, 5.0))

    assert len(calls) == 1
    assert tracker.rotator_command_state["overlap_lane"] == 1


def test_overlap_mode_replans_after_planned_pass_ends(monkeypatch):
    tracker = _DummyTracker("0_450")
    tracker.current_norad_id = 12345
    handler = RotatorHandler(tracker)
    calls = []
    now = datetime.now(timezone.utc)

    def _predicted_passes(**kwargs):
        calls.append(kwargs)
        return {
            "success": True,
            "data": [
                {
                    "event_start": (now - timedelta(minutes=1)).isoformat(),
                    "event_end": (now + timedelta(minutes=4)).isoformat(),
                    "crosses_north": False,
                    "start_azimuth": 50.0,
                    "end_azimuth": 355.0,
                }
            ],
        }

    monkeypatch.setattr("tracker.rotatorhandler.calculate_next_events", _predicted_passes)
    satellite = {
        "norad_id": 12345,
        "tle1": "1 12345U 00000A",
        "tle2": "2 12345  90.0000",
    }

    handler.plan_overlap_lane(satellite, {"lat": 52.0, "lon": 13.0}, (50.0, 5.0))
    tracker.rotator_command_state["overlap_plan_pass_end"] = time.time() - 1.0
    handler.plan_overlap_lane(satellite, {"lat": 52.0, "lon": 13.0}, (50.0, 5.0))

    assert len(calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("minutes_before_aos", [0, 40, 58])
@pytest.mark.parametrize(
    "real_pass, first_az, last_az",
    [
        (_NORTH_CROSSING_PASS, 441.0, 355.0),
        (_OVERHEAD_PASS, 373.0, 192.0),
        (_LONG_PASS, 418.0, 351.0),
    ],
    ids=["north-crossing", "overhead", "longer-than-the-first-forecast"],
)
async def test_overlap_mode_starts_a_north_crossing_pass_on_the_high_lane(
    monkeypatch, real_pass, first_az, last_az, minutes_before_aos
):
    tracker, azimuths, forecasts = await _follow_pass(monkeypatch, real_pass, minutes_before_aos)

    # However long the tracker waited, the pass runs down from the high lane
    # without the full turn a low start would need at north.
    assert azimuths[0] == pytest.approx(first_az, abs=1.5)
    assert azimuths[-1] == pytest.approx(last_az, abs=3.0)
    assert _largest_step(azimuths) < 45.0
    # One plan lasts to LOS, so the lane is never decided again mid-pass.
    started = real_pass.aos - timedelta(minutes=minutes_before_aos)
    assert {when for when, _ in forecasts} == {started}
    assert tracker.rotator_command_state["overlap_plan_pass_end"] == pytest.approx(
        real_pass.los.timestamp(), abs=2.0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "real_pass, minutes_before_aos, hours",
    [
        (_NORTH_CROSSING_PASS, 40, [1.0]),
        (_NORTH_CROSSING_PASS, 58, [1.0, 24.0]),
        (_LONG_PASS, 40, [1.0, 24.0]),
    ],
)
async def test_overlap_mode_looks_further_only_for_a_pass_the_forecast_cuts_off(
    monkeypatch, real_pass, minutes_before_aos, hours
):
    _, _, forecasts = await _follow_pass(monkeypatch, real_pass, minutes_before_aos)

    assert [covered for _, covered in forecasts] == hours


@pytest.mark.asyncio
async def test_overlap_mode_keeps_low_lane_for_a_clockwise_pass_from_the_overlap(monkeypatch):
    tracker, azimuths, _ = await _follow_pass(monkeypatch, _CLOCKWISE_PASS, 40)

    # Rises at 19 and moves away from north: no high lane, as before.
    assert tracker.rotator_command_state["overlap_plan_lane"] is None
    assert azimuths[0] == pytest.approx(19.0, abs=1.0)
    assert azimuths[-1] == pytest.approx(179.0, abs=3.0)
    assert azimuths == sorted(azimuths)


@pytest.mark.parametrize(
    "start_azimuth, peak_azimuth, end_azimuth, lane",
    [
        (50.0, 20.0, 355.0, 1),  # passes north after the peak
        (10.0, 350.0, 60.0, 1),  # passes north before the peak and comes back
        (13.0, 282.0, 192.0, 1),  # turns 181 degrees through north
        (50.0, 30.0, 10.0, None),  # moves toward north and stops short of it
        (10.0, 100.0, 192.0, None),  # turns 182 degrees through south
    ],
)
def test_overlap_mode_needs_the_high_lane_only_when_the_pass_falls_below_north(
    start_azimuth, peak_azimuth, end_azimuth, lane
):
    tracker = _DummyTracker("0_450")
    handler = RotatorHandler(tracker)

    handler._plan_overlap_lane_for_pass(
        {
            "crosses_north": lane == 1,
            "start_azimuth": start_azimuth,
            "peak_azimuth": peak_azimuth,
            "end_azimuth": end_azimuth,
        },
        current_bearing_az=start_azimuth,
        current_elevation=0.0,
    )

    assert tracker.rotator_command_state["overlap_lane"] == lane


def test_overlap_mode_plans_a_pass_in_progress_from_the_live_bearing(monkeypatch):
    tracker = _DummyTracker("0_450")
    tracker.current_norad_id = 12345
    handler = RotatorHandler(tracker)
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(
        "tracker.rotatorhandler.calculate_next_events",
        lambda **kwargs: {
            "success": True,
            "data": [
                _upcoming_north_crossing_pass(
                    event_start=(now - timedelta(minutes=8)).isoformat(),
                    event_end=(now + timedelta(minutes=4)).isoformat(),
                )
            ],
        },
    )

    # The pass rose at 50 but is past north by now: 350 has no +360 position.
    handler.plan_overlap_lane(_PLAN_SATELLITE, {"lat": 52.0, "lon": 13.0}, (350.0, 5.0))

    assert tracker.rotator_command_state["overlap_plan_lane"] is None
    assert tracker.rotator_command_state["overlap_plan_pass_end"] is not None


def test_overlap_mode_does_not_switch_lane_above_the_preposition_elevation(monkeypatch):
    tracker = _DummyTracker("0_450")
    tracker.current_norad_id = 12345
    handler = RotatorHandler(tracker)
    now = datetime.now(timezone.utc)
    in_progress = _upcoming_north_crossing_pass(
        event_start=(now - timedelta(minutes=3)).isoformat(),
        event_end=(now + timedelta(minutes=9)).isoformat(),
    )
    monkeypatch.setattr(
        "tracker.rotatorhandler.calculate_next_events",
        lambda **kwargs: {"success": True, "data": [in_progress]},
    )

    handler.plan_overlap_lane(_PLAN_SATELLITE, {"lat": 52.0, "lon": 13.0}, (40.0, 16.0))
    assert tracker.rotator_command_state["overlap_plan_lane"] is None

    # The same pass planned at the preposition limit may still take the lane.
    handler.reset_overlap_lane_plan()
    handler.plan_overlap_lane(_PLAN_SATELLITE, {"lat": 52.0, "lon": 13.0}, (40.0, 15.0))
    assert tracker.rotator_command_state["overlap_plan_lane"] == 1


@pytest.mark.asyncio
async def test_overlap_mode_keeps_a_high_lane_in_use_when_an_endless_pass_is_planned_again(
    monkeypatch,
):
    tracker = _DummyTracker("0_450")
    tracker.current_norad_id = 12345
    tracker.rotator_data.update(az=402.0, el=40.0)
    handler = RotatorHandler(tracker)
    calls = []
    sent = []
    now = datetime.now(timezone.utc)

    def _predicted_passes(**kwargs):
        calls.append(kwargs["hours"])
        horizon = now + timedelta(hours=kwargs["hours"])
        in_progress = _upcoming_north_crossing_pass(
            event_start=(now - timedelta(hours=5)).isoformat(),
            event_end=horizon.isoformat(),
            estimated_end=True,
        )
        return {"success": True, "data": [in_progress]}

    async def _capture_issue(target_az, target_el):
        sent.append(target_az)

    monkeypatch.setattr("tracker.rotatorhandler.calculate_next_events", _predicted_passes)
    handler._issue_rotator_command = _capture_issue

    # Both forecasts end inside the pass. It is planned to the end of the longer
    # one, high in the sky, where the plan itself selects no lane.
    handler.plan_overlap_lane(_PLAN_SATELLITE, {"lat": 52.0, "lon": 13.0}, (38.0, 40.0))
    handler.plan_overlap_lane(_PLAN_SATELLITE, {"lat": 52.0, "lon": 13.0}, (38.0, 40.0))
    assert calls == [1.0, 24.0]
    assert tracker.rotator_command_state["overlap_plan_pass_end"] == pytest.approx(
        (now + timedelta(hours=24)).timestamp()
    )
    assert tracker.rotator_command_state["overlap_plan_lane"] is None

    # The mount already stands on the high lane and stays there.
    await handler.control_rotator_position((38.0, 40.0))
    assert sent == [398.0]


def test_overlap_mode_keeps_low_lane_when_an_upcoming_pass_has_no_azimuths(monkeypatch):
    tracker = _DummyTracker("0_450")
    tracker.current_norad_id = 12345
    handler = RotatorHandler(tracker)
    incomplete = _upcoming_north_crossing_pass()
    del incomplete["start_azimuth"]
    monkeypatch.setattr(
        "tracker.rotatorhandler.calculate_next_events",
        lambda **kwargs: {"success": True, "data": [incomplete]},
    )

    handler.plan_overlap_lane(_PLAN_SATELLITE, {"lat": 52.0, "lon": 13.0}, (190.0, -60.0))

    assert tracker.rotator_command_state["overlap_lane"] is None
    assert tracker.rotator_command_state["overlap_plan_lane"] is None


@pytest.mark.parametrize("azimuth_mode", ["0_360", "-180_180"])
def test_other_azimuth_modes_never_run_the_overlap_plan(monkeypatch, azimuth_mode):
    tracker = _DummyTracker(azimuth_mode)
    tracker.current_norad_id = 12345
    handler = RotatorHandler(tracker)
    before = dict(tracker.rotator_command_state)

    def _unexpected_forecast(**kwargs):
        raise AssertionError("no pass forecast outside 0_450 mode")

    monkeypatch.setattr("tracker.rotatorhandler.calculate_next_events", _unexpected_forecast)

    handler.plan_overlap_lane(_PLAN_SATELLITE, {"lat": 52.0, "lon": 13.0}, (190.0, -60.0))

    assert tracker.rotator_command_state == before


@pytest.mark.asyncio
async def test_overlap_mode_keeps_locked_high_lane_until_ambiguity_ends():
    tracker = _DummyTracker("0_450")
    tracker.rotator_data["az"] = 385.0
    tracker.rotator_command_state["overlap_lane"] = 1
    handler = RotatorHandler(tracker)
    sent = []

    async def _capture_issue(target_az, target_el):
        sent.append((target_az, target_el))

    handler._issue_rotator_command = _capture_issue

    # Ambiguous bearing keeps the locked +360 lane.
    await handler.control_rotator_position((30.0, 45.0))
    assert sent[-1] == (390.0, 45.0)
    assert tracker.rotator_command_state["overlap_lane"] == 1

    # Once bearing is no longer ambiguous in 0_450, lock is cleared.
    await handler.control_rotator_position((350.0, 45.0))
    assert sent[-1] == (350.0, 45.0)
    assert tracker.rotator_command_state["overlap_lane"] is None


@pytest.mark.asyncio
async def test_overlap_mode_does_not_lock_high_lane_for_ccw_trend():
    tracker = _DummyTracker("0_450")
    tracker.rotator_data["az"] = 25.0
    handler = RotatorHandler(tracker)
    sent = []

    async def _capture_issue(target_az, target_el):
        sent.append((target_az, target_el))

    handler._issue_rotator_command = _capture_issue

    # Counterclockwise trend near north should not force +360 pre-positioning.
    await handler.control_rotator_position((20.0, 45.0))
    await handler.control_rotator_position((25.0, 45.0))
    await handler.control_rotator_position((30.0, 45.0))

    assert sent == [(20.0, 45.0), (25.0, 45.0), (30.0, 45.0)]
    assert tracker.rotator_command_state.get("overlap_lane") is None


def test_target_within_tolerance_handles_wraparound():
    tracker = _DummyTracker("0_360")
    handler = RotatorHandler(tracker)

    tracker.az_tolerance = 3.0
    tracker.el_tolerance = 2.0

    assert handler._target_within_tolerance(359.0, 45.0, 1.0, 45.0)


def test_target_within_tolerance_handles_mixed_azimuth_representations():
    tracker = _DummyTracker("-180_180")
    handler = RotatorHandler(tracker)

    tracker.az_tolerance = 2.0
    tracker.el_tolerance = 2.0

    assert handler._target_within_tolerance(270.0, 20.0, -90.0, 20.0)


def test_target_within_tolerance_in_overlap_mode_uses_absolute_distance():
    tracker = _DummyTracker("0_450")
    handler = RotatorHandler(tracker)

    tracker.az_tolerance = 2.0
    tracker.el_tolerance = 2.0

    assert not handler._target_within_tolerance(85.0, 20.0, 445.0, 20.0)
    assert handler._target_within_tolerance(444.5, 20.0, 445.0, 20.0)


@pytest.mark.asyncio
async def test_in_flight_command_settles_across_0_360_boundary():
    tracker = _DummyTracker("0_360")
    handler = RotatorHandler(tracker)

    tracker.rotator_data["az"] = 359.0
    tracker.rotator_data["el"] = 45.0
    tracker.rotator_command_state.update(
        {
            "in_flight": True,
            "target_az": 1.0,
            "target_el": 45.0,
            "last_command_ts": time.time(),
            "settle_hits": 0,
        }
    )
    tracker.rotator_settle_hits_required = 2
    tracker.rotator_retarget_threshold_deg = 999.0
    tracker.rotator_command_refresh_sec = 999.0

    async def _noop_issue(target_az, target_el):
        return None

    handler._issue_rotator_command = _noop_issue

    await handler.control_rotator_position((1.0, 45.0))
    await handler.control_rotator_position((1.0, 45.0))

    assert tracker.rotator_command_state["in_flight"] is False
    assert tracker.rotator_data["slewing"] is False


@pytest.mark.asyncio
async def test_in_flight_marks_not_slewing_immediately_when_target_is_reached():
    tracker = _DummyTracker("0_360")
    handler = RotatorHandler(tracker)

    tracker.rotator_data["az"] = 100.0
    tracker.rotator_data["el"] = 30.0
    tracker.rotator_data["slewing"] = True
    tracker.rotator_command_state.update(
        {
            "in_flight": True,
            "target_az": 100.0,
            "target_el": 30.0,
            "last_command_ts": time.time(),
            "settle_hits": 0,
        }
    )
    tracker.rotator_settle_hits_required = 2
    tracker.rotator_retarget_threshold_deg = 999.0
    tracker.rotator_command_refresh_sec = 999.0

    async def _noop_issue(target_az, target_el):
        return None

    handler._issue_rotator_command = _noop_issue

    await handler.control_rotator_position((100.0, 30.0))

    assert tracker.rotator_command_state["in_flight"] is True
    assert tracker.rotator_command_state["settle_hits"] == 1
    assert tracker.rotator_data["slewing"] is False


@pytest.mark.asyncio
async def test_in_flight_settle_completion_does_not_reissue_due_to_refresh():
    tracker = _DummyTracker("0_360")
    handler = RotatorHandler(tracker)

    tracker.rotator_data["az"] = 120.0
    tracker.rotator_data["el"] = 35.0
    tracker.rotator_data["slewing"] = True
    tracker.rotator_command_state.update(
        {
            "in_flight": True,
            "target_az": 120.0,
            "target_el": 35.0,
            "last_command_ts": time.time(),
            "settle_hits": 1,
        }
    )
    tracker.rotator_settle_hits_required = 2
    tracker.rotator_command_refresh_sec = 6.0

    issued = []

    async def _capture_issue(target_az, target_el):
        issued.append((target_az, target_el))

    handler._issue_rotator_command = _capture_issue

    await handler.control_rotator_position((120.0, 35.0))

    assert issued == []
    assert tracker.rotator_command_state["in_flight"] is False
    assert tracker.rotator_data["slewing"] is False


@pytest.mark.asyncio
async def test_state_change_to_tracking_does_not_force_connected_flags_on_connect_failure():
    tracker = _DummyTracker("0_360")
    tracker.rotator_controller = None
    tracker.rotator_data.update(
        {
            "connected": False,
            "tracking": False,
            "stopped": True,
            "parked": False,
            "error": True,
        }
    )
    handler = RotatorHandler(tracker)

    async def _failed_connect():
        tracker.rotator_controller = None
        tracker.rotator_data["connected"] = False
        tracker.rotator_data["error"] = True

    handler.connect_to_rotator = _failed_connect

    await handler.handle_rotator_state_change("disconnected", "tracking")

    assert tracker.rotator_data["connected"] is False
    assert tracker.rotator_data["tracking"] is False


@pytest.mark.asyncio
async def test_update_hardware_position_unwraps_overlap_reading_to_absolute_turn():
    tracker = _DummyTracker("0_450")
    tracker.rotator_data["az"] = 430.0

    class _Controller:
        async def get_position(self):
            return 10.0, 35.0

    tracker.rotator_controller = _Controller()
    handler = RotatorHandler(tracker)

    await handler.update_hardware_position()

    assert tracker.rotator_data["az"] == 370.0
    assert tracker.rotator_data["el"] == 35.0


@pytest.mark.asyncio
async def test_update_hardware_position_preserves_absolute_overlap_reading():
    tracker = _DummyTracker("0_450")
    tracker.rotator_data["az"] = 10.0

    class _Controller:
        async def get_position(self):
            return 370.0, 35.0

    tracker.rotator_controller = _Controller()
    handler = RotatorHandler(tracker)

    await handler.update_hardware_position()

    assert tracker.rotator_data["az"] == 370.0
    assert tracker.rotator_data["el"] == 35.0


@pytest.mark.asyncio
async def test_update_hardware_position_keeps_wrapped_overlap_reading_on_cold_start():
    tracker = _DummyTracker("0_450")
    tracker.rotator_data["az"] = None

    class _Controller:
        async def get_position(self):
            return 20.0, 35.0

    tracker.rotator_controller = _Controller()
    handler = RotatorHandler(tracker)

    await handler.update_hardware_position()

    assert tracker.rotator_data["az"] == 20.0
    assert tracker.rotator_data["el"] == 35.0


@pytest.mark.asyncio
async def test_overlap_mode_reports_error_when_extended_command_is_rejected():
    tracker = _DummyTracker("0_450")
    tracker.rotator_data["az"] = 430.0
    sent = []

    class _Controller:
        async def set_position(self, target_az, target_el):
            sent.append((target_az, target_el))
            raise RuntimeError("Failed to set position: RPRT -17")
            yield

    tracker.rotator_controller = _Controller()
    handler = RotatorHandler(tracker)

    await handler.control_rotator_position((20.0, 45.0))

    assert sent == [(380.0, 45.0)]
    assert tracker.rotator_data["error"] is True
    assert tracker.rotator_data["stopped"] is True
    assert tracker.rotator_data["outofbounds"] is True
    assert tracker.rotator_command_state["in_flight"] is False
    assert len(tracker.queue_out.items) == 1
