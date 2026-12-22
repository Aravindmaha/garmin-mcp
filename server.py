"""Garmin MCP server for Poke (FastMCP, streamable HTTP).

Secrets come from environment variables only:
  GARMIN_API_KEY   your Garmin Connect Personal API key
  MCP_AUTH_TOKEN   a long random string; paste the same value into Poke's "API Key" field
Optional:
  GARMIN_API_BASE  default https://personal.connectapi.garmin.com
  PORT             default 8000
"""
import asyncio
import base64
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

BASE = os.getenv("GARMIN_API_BASE", "https://personal.connectapi.garmin.com").rstrip("/")
TOKEN_URL = f"{BASE}/personalapitoken-service/personal-api/personal-api-key/token"

INSTRUCTIONS = """\
Garmin Connect data for the owner of this server (one person's own watch/health data).
Use these tools when the user asks about their Garmin data: steps, heart rate, sleep,
stress, HRV, body battery, workouts/activities, weight.
- Dates are YYYY-MM-DD. `date` is the LAST day to include; `days` is how many days back
  from it (so days=7 means the last week). Default date is today (UTC), so if the user
  is in a timezone ahead of UTC and asks about "today", pass their local date.
- Start with garmin_daily_summary for general "how was my day / week" questions,
  garmin_sleep for sleep, garmin_activities for workouts, garmin_hrv / garmin_body_battery
  for recovery.
- Data syncs from the watch to Garmin Connect first, so very recent data can be missing
  until the watch has synced.
- Weight values are in grams. Keep ranges short unless the user asks for a trend.
- garmin_raw_get is a fallback for any other Garmin Personal API path.
"""

mcp = FastMCP(name="Garmin", instructions=INSTRUCTIONS)

# --- Garmin auth -----------------------------------------------------------

_token = {"value": None, "expires": 0.0}
_token_lock = asyncio.Lock()


def _client() -> httpx.AsyncClient:  # overridden in tests
    return httpx.AsyncClient(timeout=30)


def _jwt_exp(tok: str) -> float | None:
    try:
        payload = tok.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        return float(json.loads(base64.urlsafe_b64decode(payload))["exp"])
    except Exception:
        return None


async def _access_token(force: bool = False) -> str:
    api_key = (os.getenv("GARMIN_API_KEY") or "").strip()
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
        text = r.text.strip()
        tok = text
        if text.startswith("{"):  # tolerate a JSON response too
            body = r.json()
            tok = body.get("access_token") or body.get("accessToken") or body.get("token") or ""
        tok = tok.strip().strip('"')
        if not tok:
            raise RuntimeError("Garmin token response had no access token.")
        exp = _jwt_exp(tok) or (time.time() + 23 * 3600)
        _token["value"] = tok
        _token["expires"] = min(exp, time.time() + 23 * 3600) - 120
        return tok


async def _get(path: str, params: dict | None = None):
    url = path if path.startswith("http") else f"{BASE}/{path.lstrip('/')}"
    r = None
    for attempt in (0, 1):
        tok = await _access_token(force=bool(attempt))
        async with _client() as c:
            r = await c.get(url, params=params, headers={"Authorization": f"Bearer {tok}"})
        if r.status_code == 401 and attempt == 0:
            continue  # token expired early; refresh once
        break
    if r.status_code == 429:
        raise RuntimeError("Garmin rate limit hit. Try again in a minute.")
    if r.status_code >= 400:
        raise RuntimeError(f"Garmin returned HTTP {r.status_code} for {path}: {r.text[:300]}")
    try:
        return r.json()
    except Exception:
        return {"raw": r.text[:2000]}


def _parse_date(s: str | None) -> dt.date:
    if not s:
        return dt.datetime.now(dt.timezone.utc).date()
    return dt.date.fromisoformat(s)


def _window(date: str | None, days: int, max_days: int) -> tuple[str, str]:
    days = max(1, min(int(days), max_days))
    end = _parse_date(date)
    return (end - dt.timedelta(days=days - 1)).isoformat(), end.isoformat()


# --- Tools -----------------------------------------------------------------

@mcp.tool
async def garmin_daily_summary(date: str | None = None, days: int = 1):
    """Daily totals: steps, distance, calories, heart rate (resting/avg/max), stress, intensity minutes.
    date = last day to include (YYYY-MM-DD, default today UTC); days = how many days back (max 60)."""
    a, b = _window(date, days, 60)
    return await _get("usersummary-service/v2/dailysummaries", {"startDate": a, "endDate": b})


@mcp.tool
async def garmin_sleep(date: str | None = None, days: int = 1):
    """Sleep per night: duration, stages (deep/light/REM/awake), sleep score.
    date = the morning/last day to include (YYYY-MM-DD, default today UTC); days = nights back (max 31)."""
    a, b = _window(date, days, 31)
    return await _get("sleep-service/sleep/dailySleepSummariesByDate", {"startDate": a, "endDate": b})


@mcp.tool
async def garmin_activities(date: str | None = None, days: int = 7, limit: int = 20):
    """Workouts and activities (runs, rides, walks, gym): type, duration, distance, calories, heart rate.
    date = last day to include (default today UTC); days = how many days back (max 90); limit = max activities (max 50)."""
    a, b = _window(date, days, 90)
    return await _get(
        "activitylist-service/activities/search/activities",
        {"start": 0, "limit": max(1, min(int(limit), 50)), "startDate": a, "endDate": b},
    )


@mcp.tool
async def garmin_activity_detail(activity_id: int):
    """Full details for one activity, using an activity id from garmin_activities."""
    return await _get(f"activity-service/activity/{int(activity_id)}")


@mcp.tool
async def garmin_stress(date: str | None = None, days: int = 1):
    """Daily stress levels. date = last day (default today UTC); days = how many days back (max 28)."""
    a, b = _window(date, days, 28)
    return await _get(f"usersummary-service/stats/stress/daily/{a}/{b}")


@mcp.tool
async def garmin_steps(date: str | None = None, days: int = 7):
    """Daily step counts and goals. date = last day (default today UTC); days = how many days back (max 60)."""
    a, b = _window(date, days, 60)
    return await _get(f"usersummary-service/stats/steps/daily/{a}/{b}")


@mcp.tool
async def garmin_heart_rate(date: str | None = None):
    """Heart rate through one day (resting, min, max, time series). date = YYYY-MM-DD (default today UTC)."""
    d = _parse_date(date).isoformat()
    return await _get("wellness-service/wellness/dailyHeartRate", {"date": d})


@mcp.tool
async def garmin_hrv(date: str | None = None, days: int = 7):
    """Heart rate variability summaries (recovery indicator). date = last day; days = how many days back (max 31)."""
    a, b = _window(date, days, 31)
    return await _get(f"hrv-service/hrv/daily/{a}/{b}")


@mcp.tool
async def garmin_body_battery(date: str | None = None, days: int = 7):
    """Body Battery energy levels per day. date = last day; days = how many days back (max 31)."""
    a, b = _window(date, days, 31)
    return await _get("wellness-service/wellness/bodyBattery/reports/daily", {"startDate": a, "endDate": b})


@mcp.tool
async def garmin_weight(date: str | None = None, days: int = 30):
    """Weight / body composition measurements (weights are in GRAMS). date = last day; days = how many days back (max 365)."""
    a, b = _window(date, days, 365)
    return await _get(f"weight-service/weight/range/{a}/{b}", {"includeAll": "true"})


@mcp.tool
async def garmin_raw_get(path: str, params_json: str = "{}"):
    """Fallback: GET any Garmin Personal API path, e.g. path='fitnessage-service/fitnessage/v2/2026-12-22'.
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
