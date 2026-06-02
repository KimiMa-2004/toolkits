"""
Production data pipeline.

On ``import toolkits.production`` the trading calendar CSVs are
automatically refreshed — but at most **once per day** thanks to
``@daily_run`` from ``toolkits.tasklog``.
"""

from toolkits.tasklog.tracker import daily_run
from toolkits.production.load_canlendar import load_calendars


@daily_run(name="load_calendars", logger=None)
def _auto_load_calendars():
    """Refresh canlendar.csv & fundamental_canlendar.csv (once per day)."""
    load_calendars()


def run_production():
    """
    Public entry-point: ensure calendars are up-to-date, then run the
    production pipeline.  Calendars are refreshed at most once per day;
    the pipeline itself runs unconditionally on every call.

    (Placeholder — add your actual pipeline steps here.)
    """
    _auto_load_calendars()

_auto_load_calendars()