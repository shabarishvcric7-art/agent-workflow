"""
Run schedule for this deployed app.

The platform's deploy-with-schedule writes the schedule into the app's
APP_SCHEDULE setting (JSON). At each slot the app runs the workflow itself,
with the same runner as a chat turn, and records the run for Run History. No
setting, no scheduler: the app behaves exactly as it did before.

Several replicas may run the same schedule; a Redis key per slot makes sure
only one of them runs it.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

# APScheduler is imported where it is used, not here: app.py imports this
# module unconditionally, and an app built on an older base image (without
# APScheduler) must still start when it has no schedule.

logger = logging.getLogger(__name__)

APP_SCHEDULE_ENV = "APP_SCHEDULE"


def schedule_owner(app_id: Any) -> str:
    """Owner recorded on the runs an app's schedule starts.

    They belong to the app, not to a person, so any signed-in user of THAT app
    may see them. The app id is part of it because the run store is shared
    by every deployed app.
    """
    return f"app:{app_id}:schedule"

#: How late a slot may still run (e.g. after a restart). Also bounds the
#: window used to find which slot a firing belongs to.
MISFIRE_GRACE_SECONDS = 300
#: How far back a start-up looks for the slot it missed while the app was not
#: running. A slot the Redis claim shows as already run is not run again.
CATCH_UP_WINDOW_SECONDS = 6 * 3600
#: How long after start-up the catch-up looks (lets the workflow services connect).
_CATCH_UP_DELAY_SECONDS = 15
_SLOT_KEY_TTL_SECONDS = 2 * 24 * 3600
_REPEATS = {"once", "minutes", "hours", "daily", "weekly", "monthly"}
#: Every N minutes / every N hours: the allowed N for each, inclusive.
INTERVAL_RANGES = {"minutes": (1, 59), "hours": (1, 24)}
#: Every N minutes / hours may run only for this many hours a day, inclusive.
WINDOW_HOURS_RANGE = (1, 23)

#: (title, task, slot iso) -> run id. Runs the slot and records the run,
#: including its failure; it does not raise for a failed run.
Run = Callable[[str, str | None, str], Awaitable[str]]
Claim = Callable[[str, int], Awaitable[bool]]
#: The schedule as last changed from Run History (``schedule``, ``paused``),
#: or None when never changed. Read before every run so a change made on one
#: replica, or by the UI, applies to all of them.
Refresh = Callable[[], Awaitable[dict[str, Any] | None]]


def load_schedule(raw: str | None) -> dict[str, Any] | None:
    """Parse APP_SCHEDULE. A bad value is logged and ignored, never fatal."""
    if not raw or not raw.strip():
        return None
    try:
        cfg = json.loads(raw)
        if not isinstance(cfg, dict) or cfg.get("repeat") not in _REPEATS:
            raise ValueError(f"repeat must be one of {sorted(_REPEATS)}")
        if cfg["repeat"] in INTERVAL_RANGES:
            low, high = INTERVAL_RANGES[cfg["repeat"]]
            interval = cfg.get("interval")
            if isinstance(interval, bool) or not isinstance(interval, int) or not low <= interval <= high:
                raise ValueError(
                    f"every-{cfg['repeat']} needs an interval between {low} and {high}"
                )
            window = cfg.get("window_hours")
            if window is not None:
                low, high = WINDOW_HOURS_RANGE
                if isinstance(window, bool) or not isinstance(window, int) or not low <= window <= high:
                    raise ValueError(f"window_hours must be between {low} and {high}")
            days = cfg.get("weekly_days")
            if days is not None and (
                not isinstance(days, list)
                or not days
                or any(isinstance(d, bool) or not isinstance(d, int) or not 0 <= d <= 6 for d in days)
            ):
                raise ValueError("weekly_days must be between 0 (Mon) and 6 (Sun)")
        ZoneInfo(cfg.get("timezone") or "UTC")
        datetime.fromisoformat(cfg["start_at"])
        if not str(cfg.get("ticket_title") or "").strip():
            raise ValueError("ticket_title is required")
        return cfg
    except Exception as exc:  # noqa: BLE001 - a bad schedule must not stop the app
        logger.error("Ignoring invalid %s: %s", APP_SCHEDULE_ENV, exc)
        return None


def build_trigger(cfg: dict[str, Any]):
    """APScheduler trigger for a validated schedule, in the schedule's timezone."""
    from apscheduler.triggers.cron import CronTrigger
    from apscheduler.triggers.date import DateTrigger
    from apscheduler.triggers.interval import IntervalTrigger

    tz = ZoneInfo(cfg.get("timezone") or "UTC")
    start = datetime.fromisoformat(cfg["start_at"]).replace(tzinfo=tz)
    if cfg["repeat"] == "once":
        return DateTrigger(run_date=start, timezone=tz)

    end = None
    if cfg.get("end_date"):
        end_day = datetime.fromisoformat(str(cfg["end_date"])).date()
        end = datetime.combine(end_day, time(23, 59, 59), tzinfo=tz)

    if cfg["repeat"] in INTERVAL_RANGES:
        step = timedelta(**{cfg["repeat"]: int(cfg["interval"])})
        window = cfg.get("window_hours")
        days = cfg.get("weekly_days")
        if window or days:
            return _windowed_trigger_class()(
                start=start,
                step=step,
                window=timedelta(hours=int(window)) if window else None,
                days=frozenset(int(d) for d in days) if days else None,
                end=end,
                tz=tz,
            )
        # Every N minutes or hours, counted from the start time: that is the
        # first run, and every slot after it is a whole number of intervals on.
        return IntervalTrigger(
            **{cfg["repeat"]: int(cfg["interval"])},
            start_date=start,
            end_date=end,
            timezone=tz,
        )

    fields: dict[str, Any] = {"hour": start.hour, "minute": start.minute}
    if cfg["repeat"] == "weekly":
        # Platform and APScheduler agree: 0 = Monday .. 6 = Sunday.
        fields["day_of_week"] = ",".join(str(d) for d in cfg["weekly_days"])
    elif cfg["repeat"] == "monthly":
        fields["day"] = str(cfg["monthly_day"])  # 1-28 or "last"
    return CronTrigger(start_date=start, end_date=end, timezone=tz, **fields)


_WINDOWED_TRIGGER: type | None = None


def _windowed_trigger_class() -> type:
    """The every-N trigger limited to a daily window and to some weekdays.

    Built on first use: it subclasses APScheduler's BaseTrigger, and this
    module must import without APScheduler (see the note at the top).
    """
    global _WINDOWED_TRIGGER
    if _WINDOWED_TRIGGER is not None:
        return _WINDOWED_TRIGGER

    from apscheduler.triggers.base import BaseTrigger

    class WindowedIntervalTrigger(BaseTrigger):
        """Every ``step``, inside each day's window, on the chosen weekdays.

        A window opens at the start time each day and lasts ``window`` (or
        the whole day when unset). Slots are the window's opening plus a whole
        number of steps, so every day starts at the same time; a slot at or
        after the window's end is not run. ``days`` uses 0 = Monday .. 6 =
        Sunday and is the day the window opens on.
        """

        def __init__(self, start, step, window, days, end, tz):
            self.start = start
            self.step = step
            self.window = window
            self.days = days
            self.end = end
            self.tz = tz

        def _day_window(self, day):
            if self.window is not None:
                opens = datetime.combine(day, self.start.time(), tzinfo=self.tz)
                return opens, opens + self.window
            # All day: the slots keep the start time's phase within the day.
            midnight = datetime.combine(day, time(0, 0), tzinfo=self.tz)
            into_day = timedelta(hours=self.start.hour, minutes=self.start.minute)
            return midnight + into_day % self.step, midnight + timedelta(days=1)

        def first_slot_from(self, when):
            """The first slot at or after ``when``; None when there is none."""
            when = max(when.astimezone(self.tz), self.start)
            # A window that opened yesterday may still be open.
            day = when.date() - timedelta(days=1)
            for _ in range(800):
                opens, closes = self._day_window(day)
                day += timedelta(days=1)
                if self.days is not None and opens.weekday() not in self.days:
                    continue
                if closes <= when:
                    continue
                if self.end is not None and opens > self.end:
                    return None
                steps = 0
                if when > opens:
                    steps = -((opens - when) // self.step)  # ceiling
                slot = opens + steps * self.step
                if slot >= closes:
                    continue
                if self.end is not None and slot > self.end:
                    return None
                return slot
            return None

        def get_next_fire_time(self, previous_fire_time, now):
            if previous_fire_time is not None:
                return self.first_slot_from(previous_fire_time + timedelta(microseconds=1))
            return self.first_slot_from(now)

        def __str__(self):
            days = ",".join(str(d) for d in sorted(self.days)) if self.days else "all"
            return f"windowed_interval[{self.step}, window={self.window}, days={days}]"

        def __repr__(self):
            return f"<WindowedIntervalTrigger ({self})>"

    _WINDOWED_TRIGGER = WindowedIntervalTrigger
    return _WINDOWED_TRIGGER


def slot_for(
    trigger, now: datetime, window_seconds: int = MISFIRE_GRACE_SECONDS
) -> datetime | None:
    """The scheduled time this firing belongs to: the slot within ``window_seconds``
    before ``now``, if any.

    Every replica derives the same value from the trigger, whatever its own
    clock jitter, so it can be used as the once-per-slot key.
    """
    earliest = now - timedelta(seconds=window_seconds)
    slot = trigger.get_next_fire_time(None, earliest)
    if slot is None or slot > now:
        return None
    # A daily or weekly schedule has at most one slot in the window, but every
    # 1-4 minutes puts several there, and this firing belongs to the LATEST.
    # Taking the first returned a slot already claimed, so every run after the
    # first few would have been skipped as "already taken by another replica".
    while True:
        following = trigger.get_next_fire_time(None, slot + timedelta(seconds=1))
        # A one-time trigger answers its own date whatever it is asked, so a
        # "next" that does not move forward ends the walk too.
        if following is None or following <= slot or following > now:
            return slot
        slot = following


class AppScheduleRunner:
    """Owns the APScheduler instance for this app's single schedule.

    The schedule can be paused, resumed and replaced while the app runs (Run
    History does this; nothing is redeployed). What was changed is kept by the
    app (``refresh`` reads it back), so it survives a restart and reaches every
    replica: each one re-reads it before a run and adopts it.
    """

    JOB_ID = "app-schedule"
    _CATCH_UP_JOB_ID = "app-schedule-catch-up"

    def __init__(
        self,
        cfg: dict[str, Any],
        app_id: int,
        run: Run,
        claim: Claim,
        refresh: Refresh | None = None,
        catch_up_window_seconds: int = CATCH_UP_WINDOW_SECONDS,
    ):
        from apscheduler.schedulers.asyncio import AsyncIOScheduler

        self._cfg = cfg
        self._app_id = app_id
        self._run = run
        self._claim = claim
        self._refresh = refresh
        self._catch_up_window = catch_up_window_seconds
        self._paused = False
        self._trigger = build_trigger(cfg)
        self._scheduler = AsyncIOScheduler(
            timezone="UTC",
            job_defaults={
                "coalesce": True,
                "max_instances": 1,
                "misfire_grace_time": MISFIRE_GRACE_SECONDS,
            },
        )

    @property
    def schedule(self) -> dict[str, Any]:
        return self._cfg

    @property
    def is_paused(self) -> bool:
        return self._paused

    def start(self, paused: bool = False) -> None:
        self._scheduler.add_job(self.fire, self._trigger, id=self.JOB_ID)
        self._scheduler.start()
        if paused:
            self.pause()
        if self._catch_up_window > 0:
            # The slot missed while this app was not running is run once,
            # shortly after start-up (unless the Redis claim says it ran).
            from apscheduler.triggers.date import DateTrigger

            self._scheduler.add_job(
                self.catch_up,
                DateTrigger(
                    run_date=datetime.now(timezone.utc)
                    + timedelta(seconds=_CATCH_UP_DELAY_SECONDS)
                ),
                id=self._CATCH_UP_JOB_ID,
            )
        logger.info(
            "App schedule started%s; next run %s",
            " (paused)" if self._paused else "",
            self.next_run_at(),
        )

    def stop(self) -> None:
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)

    def pause(self) -> None:
        """Keep the schedule but run nothing until resumed."""
        self._paused = True
        if self._scheduler.running:
            self._scheduler.pause_job(self.JOB_ID)

    def resume(self) -> None:
        self._paused = False
        if self._scheduler.running:
            self._scheduler.resume_job(self.JOB_ID)

    def update(self, cfg: dict[str, Any]) -> None:
        """Replace the schedule in place; a paused schedule stays paused.

        Validated first (``build_trigger`` raises on a bad one), so a rejected
        edit changes nothing.
        """
        trigger = build_trigger(cfg)
        self._cfg = cfg
        self._trigger = trigger
        if self._scheduler.running:
            self._scheduler.reschedule_job(self.JOB_ID, trigger=trigger)
            if self._paused:
                self._scheduler.pause_job(self.JOB_ID)

    def next_run_at(self) -> str | None:
        job = self._scheduler.get_job(self.JOB_ID) if self._scheduler.running else None
        when = job.next_run_time if job else None
        return when.isoformat() if when else None

    async def _adopt_shared_state(self) -> bool:
        """Apply what Run History changed (on any replica); False while paused."""
        if self._refresh is None:
            return not self._paused
        try:
            state = await self._refresh()
        except Exception:  # noqa: BLE001 - the stored state is a convenience, not a gate
            logger.exception("Shared schedule state could not be read; using the local one")
            return not self._paused
        if state:
            cfg = state.get("schedule")
            if cfg and cfg != self._cfg:
                try:
                    self.update(cfg)
                    logger.info("Schedule updated from the shared state")
                except Exception:  # noqa: BLE001
                    logger.exception("Shared schedule state is invalid; keeping the current schedule")
            paused = bool(state.get("paused"))
            if paused != self._paused:
                if paused:
                    self.pause()
                else:
                    self.resume()
        return not self._paused

    async def catch_up(self) -> str | None:
        """Run the one slot missed while this app was not running, if any."""
        tz = ZoneInfo(self._cfg.get("timezone") or "UTC")
        now = datetime.now(tz)
        slot = slot_for(self._trigger, now, self._catch_up_window)
        if slot is None:
            return None
        logger.info("Catching up the slot %s missed while this app was not running", slot)
        return await self.fire(now, slot=slot)

    async def fire(
        self, now: datetime | None = None, slot: datetime | None = None
    ) -> str | None:
        """Run this slot unless paused, or another replica already did."""
        if not await self._adopt_shared_state():
            logger.info("Schedule is paused; slot skipped")
            return None
        tz = ZoneInfo(self._cfg.get("timezone") or "UTC")
        slot = slot or slot_for(self._trigger, now or datetime.now(tz))
        if slot is None:
            logger.warning("Schedule fired outside any slot; skipping")
            return None
        key = f"workflow:schedule:{self._app_id}:{slot.isoformat()}"
        try:
            if not await self._claim(key, _SLOT_KEY_TTL_SECONDS):
                logger.info("Slot %s already taken by another replica", slot)
                return None
        except Exception:  # noqa: BLE001
            # Without the lock two replicas could both run it; skip instead.
            logger.exception("Could not claim schedule slot %s; skipping", slot)
            return None
        try:
            run_id = await self._run(
                self._cfg["ticket_title"],
                self._cfg.get("ticket_description"),
                slot.isoformat(),
            )
            logger.info("Scheduled run %s finished as %s", slot, run_id)
            return run_id
        except Exception:  # noqa: BLE001 - one failed slot must not stop the next
            logger.exception("Scheduled run %s could not be recorded", slot)
            return None
