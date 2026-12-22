"""Garmin MCP server for Poke (FastMCP, streamable HTTP).

Secrets come from environment variables only:
  GARMIN_API_KEY   your Garmin Connect Personal API key
  MCP_AUTH_TOKEN   a long random string; paste the same value into Poke's "API Key" field
Optional:
  GARMIN_API_BASE  default https://apis.garmin.com/wellness-api/rest
  PORT             default 8000
"""
import asyncio
import datetime as dt
import json
import os
import secrets
import time

import httpx
from fastmcp import FastMCP
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse

TOKEN_URL = (
    "https://personal.connectapi.garmin.com/personalapitoken-service/"
    "personal-api/personal-api-key/token"
)
API_BASE = os.getenv("GARMIN_API_BASE", "https://apis.garmin.com/wellness-api/rest").rstrip("/")
MAX_DAYS = 14

INSTRUCTIONS = """\
Garmin Connect data for the owner of this server (one person's own watch/health data).
Use these tools when the user asks about their Garmin data: steps, heart rate, sleep,
stress, body battery-style daily stats, workouts/activities, weight/body composition.
- Dates are YYYY-MM-DD in UTC. If the user says "today" or "last night", pass today's
  date (sleep for last night is usually under today's date).
- Start with garmin_daily_summary for general "how was my day" questions,
  garmin_sleep for sleep, garmin_activities for workouts.
- Data syncs from the watch to Garmin Connect first, so very recent data can be missing
  until the watch has synced.
- Keep requests to short date ranges (a few days) unless the user asks for a trend.
- garmin_raw_get is a fallback for endpoints without a dedicated tool.
"""

mcp = FastMCP(name="Garmin", instructions=INSTRUCTIONS)

# --- Garmin auth -----------------------------------------------------------

_token = {"value": None, "expires": 0.0}
_token_lock = asyncio.Lock()


def _client() -> httpx.AsyncClient:  # overridden in tests
    return httpx.AsyncClient(timeout=30)


async def _access_token(force: bool = False) -> str:
    api_key = os.getenv("GARMIN_API_KEY")
    if not api_key:
        raise RuntimeError("GARMIN_API_KEY is not set on the server.")
    async with _token_lock:
        if not force and _token["value"] and time.time() < _token["expires"]:
            return _token["value"]
        async with _client() as c:
            r = await c.post(TOKEN_URL, headers={"Authorization": f"ApiKey {api_key}"})
        if r.status_code in (401, 403):
            raise RuntimeError(
                "Garmin rejected the API key (expired, deleted or wrong). "
                "Create a new Personal API key in Garmin Connect and update GARMIN_API_KEY."
            )
        r.raise_for_status()
        try:
            body = r.json()
            tok = body.get("access_token") or body.get("accessToken") or body.get("token")
            ttl = int(body.get("expires_in", 23 * 3600))
        except Exception:
            tok, ttl = r.text.strip().strip('"'), 23 * 3600
        if not tok:
            raise RuntimeError("Garmin token response had no access token.")
        _token["value"] = tok
        _token["expires"] = time.time() + min(ttl, 23 * 3600) - 60
        return tok


async def _get(path: str, params: dict | None = None):
    url = path if path.startswith("http") else f"{API_BASE}/{path.lstrip('/')}"
    for attempt in (0, 1):
        tok = await _access_token(force=bool(attempt))
        async with _client() as c:
            r = await c.get(url, params=params, headers={"Authorization": f"Bearer {tok}"})
        if r.status_code == 401 and attempt == 0:
            continue  # token expired early; refresh once
        break
    if r.status_code == 404:
        raise RuntimeError(f"Garmin returned 404 for {path}. That endpoint may not be available for personal keys.")
    if r.status_code == 429:
        raise RuntimeError("Garmin rate limit hit. Try again in a minute.")
    r.raise_for_status()
    try:
        return r.json()
    except Exception:
        return {"raw": r.text[:2000]}


def _day_bounds(day: dt.date) -> tuple[int, int]:
    start = dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc)
    return int(start.timestamp()), int((start + dt.timedelta(days=1)).timestamp()) - 1


def _parse_date(s: str | None) -> dt.date:
    if not s:
        return dt.datetime.now(dt.timezone.utc).date()
    return dt.date.fromisoformat(s)


async def _range(endpoint: str, date: str | None, days: int):
    """Garmin pull endpoints take a window of at most 24h, so fetch one day at a time."""
    days = max(1, min(int(days), MAX_DAYS))
    end = _parse_date(date)
    out = []
    for i in range(days):
        day = end - dt.timedelta(days=i)
        s, e = _day_bounds(day)
        data = await _get(endpoint, {"uploadStartTimeInSeconds": s, "uploadEndTimeInSeconds": e})
        out.append({"date": day.isoformat(), "data": data})
    return out


# --- Tools -----------------------------------------------------------------

@mcp.tool
async def garmin_daily_summary(date: str | None = None, days: int = 1):
    """Daily totals: steps, distance, calories, heart rate (resting/avg/max), stress, floors.
    date = last day to include (YYYY-MM-DD, default today UTC); days = how many days back (max 14)."""
    return await _range("dailies", date, days)


@mcp.tool
async def garmin_sleep(date: str | None = None, days: int = 1):
    """Sleep sessions: duration, stages (deep/light/REM/awake), sleep score and SpO2 where available.
    date = last day to include (YYYY-MM-DD, default today UTC); days = how many days back (max 14)."""
    return await _range("sleeps", date, days)


@mcp.tool
async def garmin_activities(date: str | None = None, days: int = 1):
    """Workouts and activities (runs, rides, walks, gym): type, duration, distance, calories, heart rate.
    date = last day to include (YYYY-MM-DD, default today UTC); days = how many days back (max 14)."""
    return await _range("activities", date, days)


@mcp.tool
async def garmin_stress(date: str | None = None, days: int = 1):
    """Detailed stress and body battery readings through the day.
    date = last day to include (YYYY-MM-DD, default today UTC); days = how many days back (max 14)."""
    return await _range("stressDetails", date, days)


@mcp.tool
async def garmin_body_composition(date: str | None = None, days: int = 7):
    """Weight, BMI, body fat and muscle mass entries from a Garmin scale or manual entry.
    date = last day to include (YYYY-MM-DD, default today UTC); days = how many days back (max 14)."""
    return await _range("bodyComps", date, days)


@mcp.tool
async def garmin_raw_get(path: str, params_json: str = "{}"):
    """Fallback: GET any Garmin endpoint under the API base, e.g. path='userMetrics'.
    params_json is a JSON object of query parameters."""
    return await _get(path, json.loads(params_json or "{}"))


@mcp.custom_route("/health", methods=["GET"])
async def health(_: Request):
    return PlainTextResponse("ok")


# --- Server auth (protects your health data on a public URL) ------------------

class BearerAuth:
    def __init__(self, app):
        self.app, self.token = app, os.environ["MCP_AUTH_TOKEN"]

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] != "/health":
            hdrs = dict(scope["headers"])
            given = hdrs.get(b"authorization", b"").decode()
            if not secrets.compare_digest(given, f"Bearer {self.token}"):
                await JSONResponse({"error": "unauthorized"}, status_code=401)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def build_app():
    if not os.getenv("MCP_AUTH_TOKEN"):
        raise SystemExit("Set MCP_AUTH_TOKEN (a long random string) before starting the server.")
    return mcp.http_app(path="/mcp", middleware=[Middleware(BearerAuth)])


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(build_app(), host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
