"""Session times: stored in UTC, shown in the viewer's own time zone.

Session start/end times arrive from the browser as UTC (toISOString) and are stored as naive
UTC datetimes. Everything that leaves the server marks them as UTC ("...Z") so the browser
shows them in the computer's own time zone, whatever country the clinic is in. Things the
server renders itself (PDF reports, "today" on the dashboard) use the viewer's time zone,
which every page stores in the `nm_tz` cookie (static/app.js); APP_TIMEZONE in .env is the
fallback, then the server computer's own zone.
"""
import datetime
import os
from typing import Optional

try:
    from zoneinfo import ZoneInfo
except ImportError:                       # pragma: no cover - Python < 3.9
    ZoneInfo = None

TZ_COOKIE = "nm_tz"


def utc_now() -> datetime.datetime:
    """Now, as a naive UTC datetime (the storage format)."""
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


def to_utc_naive(dt: Optional[datetime.datetime]) -> Optional[datetime.datetime]:
    """Aware datetime -> naive UTC. A naive one is taken as UTC already."""
    if dt is None or dt.tzinfo is None:
        return dt
    return dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)


def iso_utc(dt: Optional[datetime.datetime]) -> Optional[str]:
    """A stored (naive UTC) time as ISO 8601 with 'Z', for the browser to localise."""
    if dt is None:
        return None
    return to_utc_naive(dt).isoformat(timespec="seconds") + "Z"


def zone_from_name(name: Optional[str]):
    if not name or ZoneInfo is None:
        return None
    try:
        from urllib.parse import unquote
        return ZoneInfo(unquote(str(name)).strip())          # the cookie is URL-encoded ("Asia%2FKolkata")
    except Exception:
        return None


def server_zone():
    z = zone_from_name(os.environ.get("APP_TIMEZONE"))
    return z or datetime.datetime.now().astimezone().tzinfo


def viewer_zone(request=None):
    """The time zone of the person looking (cookie set by the browser), else the fallback."""
    name = None
    if request is not None:
        try:
            name = request.cookies.get(TZ_COOKIE)
        except Exception:
            name = None
    return zone_from_name(name) or server_zone()


def to_local(dt: Optional[datetime.datetime], zone=None) -> Optional[datetime.datetime]:
    """A stored (naive UTC) time in the given zone (aware)."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(zone or server_zone())


def local_today(zone=None) -> datetime.date:
    return datetime.datetime.now(zone or server_zone()).date()


def local_day_start_utc(day: datetime.date, zone=None) -> datetime.datetime:
    """Midnight of a local calendar day, as naive UTC (for comparing with stored times)."""
    z = zone or server_zone()
    return to_utc_naive(datetime.datetime.combine(day, datetime.time.min).replace(tzinfo=z))
