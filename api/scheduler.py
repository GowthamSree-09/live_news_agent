"""Runs a digest every REFRESH_HOURS while the app is open (live mode only)."""

from datetime import datetime, timedelta, timezone

from apscheduler.schedulers.background import BackgroundScheduler

import config
from pipeline.digest import start_refresh
from storage.database import latest_digest

JOB_ID = "digest"


def is_stale() -> bool:
    """True if there is no successful run in the last REFRESH_HOURS."""
    run, _ = latest_digest()
    if run is None:
        return True
    age = datetime.now(timezone.utc) - datetime.fromisoformat(run["finished_at"])
    return age > timedelta(hours=config.REFRESH_HOURS)


def start_scheduler() -> BackgroundScheduler | None:
    """Start the schedule if it is switched on. Also runs once now if the digest is old."""
    if not (config.AUTO_REFRESH and config.APP_MODE == "live"):
        return None
    scheduler = BackgroundScheduler()
    scheduler.add_job(
        start_refresh,  # the same lock as the Refresh button
        "interval",
        hours=config.REFRESH_HOURS,
        id=JOB_ID,
        max_instances=1,
        coalesce=True,
    )
    scheduler.start()
    if is_stale():
        start_refresh()
    return scheduler


def next_update(scheduler: BackgroundScheduler | None) -> str | None:
    """When the next scheduled digest starts, or None."""
    job = scheduler.get_job(JOB_ID) if scheduler else None
    return job.next_run_time.isoformat() if job else None
