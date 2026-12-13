import os
import re
import math
import time
import statistics
from datetime import datetime, date, timedelta, timezone
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Smart Thermal Hostel API", version="4.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
FIREBASE_BASE_URL = os.getenv(
    "FIREBASE_BASE_URL",
    "https://workshop-2-b62ed-default-rtdb.asia-southeast1.firebasedatabase.app"
).rstrip("/")
FIREBASE_AUTH = os.getenv("FIREBASE_AUTH", "").strip()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
TELEGRAM_BOT_URL = "https://t.me/thermalhostel_g13_bot"

# Open-Meteo (outdoor hourly forecast). Same settings as the URL you provided:
# temperature_2m + relative_humidity_2m, timezone Asia/Singapore, past_days=1, forecast_days=2
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_LATITUDE = float(os.getenv("WEATHER_LATITUDE", "2.3138"))
WEATHER_LONGITUDE = float(os.getenv("WEATHER_LONGITUDE", "102.3183"))
WEATHER_TIMEZONE = "Asia/Singapore"
WEATHER_CACHE_SECONDS = 300  # do not hit Open-Meteo more than once per 5 minutes

# Singapore / Malaysia are both UTC+8 with no daylight saving.
# (Render servers run in UTC, so datetime.now() must NOT be used for local time.)
SGT = timezone(timedelta(hours=8))

FIREBASE_NODES = {
    "indoor_live": "/live_status.json",
    "forecast_logs": "/forecast_logs.json",
    "outdoor_live": "/outdoor_live.json",
    "outdoor_logs": "/outdoor_logs.json",
    "live_comparison": "/live_comparison.json",
}

LANGUAGE_NAMES = {
    "en": "English",
    "ms": "Bahasa Melayu (Malay)",
    "zh": "Simplified Chinese (简体中文)",
    "ta": "Tamil (தமிழ்)",
}
DEFAULT_LANGUAGE = "en"
MAX_HISTORY_MESSAGES = 6
MAX_HISTORY_CHARS = 800
MAX_USER_CHARS = 1000
REQUEST_TIMEOUT = 10


# ----------------------------------------------------------------------------
# Time helpers (everything is normalised to naive Singapore/Malaysia local time)
# ----------------------------------------------------------------------------
def now_local() -> datetime:
    return datetime.now(SGT).replace(tzinfo=None)


def to_local_naive(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt
    return dt.astimezone(SGT).replace(tzinfo=None)


def parse_iso_local(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return to_local_naive(dt)


def round_to_hour(dt: datetime) -> datetime:
    return (dt + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)


def hour_key(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:00")


# ----------------------------------------------------------------------------
# Firebase helpers
# ----------------------------------------------------------------------------
def firebase_get(node: str, extra_params: Optional[dict] = None) -> Any:
    url = f"{FIREBASE_BASE_URL}{node}"
    params: Dict[str, Any] = {}
    if FIREBASE_AUTH:
        params["auth"] = FIREBASE_AUTH
    if extra_params:
        params.update(extra_params)
    response = requests.get(url, params=params or None, timeout=REQUEST_TIMEOUT)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


def get_recent_forecast_logs(days: int = 2) -> Dict[str, Any]:
    """
    forecast_logs is organised as {date: {time: entry}} and grows every day.
    Only download the newest `days` date buckets instead of the whole node.
    Falls back to the full node if the query is rejected.
    """
    try:
        data = firebase_get(
            FIREBASE_NODES["forecast_logs"],
            {"orderBy": '"$key"', "limitToLast": max(1, days)},
        )
    except requests.RequestException:
        data = firebase_get(FIREBASE_NODES["forecast_logs"])
        if isinstance(data, dict):
            keys = sorted(data.keys())[-max(1, days):]
            data = {k: data[k] for k in keys}
    return data if isinstance(data, dict) else {}


def latest_forecast_entry(forecast_logs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    best: Optional[Dict[str, Any]] = None
    best_dt = datetime.min
    for date_key in sorted(forecast_logs.keys()):
        bucket = forecast_logs[date_key]
        if not isinstance(bucket, dict):
            continue
        for time_key in sorted(bucket.keys()):
            entry = bucket[time_key]
            if not isinstance(entry, dict):
                continue
            dt = parse_iso_local(entry.get("generated_at")) or datetime.min
            if best is None or dt >= best_dt:
                best, best_dt = entry, dt
    return best


# ----------------------------------------------------------------------------
# Generic helpers
# ----------------------------------------------------------------------------
def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "" or str(value).lower() == "null":
            return None
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def pick_float(data: dict, keys: list, default: Optional[float] = None) -> Optional[float]:
    if not isinstance(data, dict):
        return default
    for key in keys:
        if key in data:
            value = safe_float(data.get(key))
            if value is not None:
                return value
    return default


def resolve_language(code: Optional[str]) -> str:
    base = (code or DEFAULT_LANGUAGE).strip().lower().split("-")[0]
    return base if base in LANGUAGE_NAMES else DEFAULT_LANGUAGE


def classify_heat_index(heat_index_c: Optional[float]) -> str:
    if heat_index_c is None:
        return "Unavailable"
    if heat_index_c < 24:
        return "Cold"
    if heat_index_c < 35:
        return "Comfortable"
    return "Hot"


def classify_thermal_tier(heat_index_c: Optional[float]) -> str:
    if heat_index_c is None:
        return "UNKNOWN"
    if heat_index_c < 24.0:
        return "COLD"
    if heat_index_c < 29.0:
        return "COOL"
    if heat_index_c < 35.0:
        return "COMFORT"
    if heat_index_c < 41.0:
        return "HOT"
    return "EXTREME"


def compute_heat_index_c(temp_c: Optional[float], humidity_pct: Optional[float]) -> Optional[float]:
    """NOAA / Rothfusz Heat Index in degrees Celsius."""
    temp_c = safe_float(temp_c)
    humidity_pct = safe_float(humidity_pct)
    if temp_c is None or humidity_pct is None:
        return None
    t_f = (float(temp_c) * 9.0 / 5.0) + 32.0
    rh = max(0.0, min(100.0, float(humidity_pct)))

    hi_simple = 0.5 * (t_f + 61.0 + ((t_f - 68.0) * 1.2) + (rh * 0.094))
    if 0.5 * (hi_simple + t_f) < 80.0:
        hi_f = hi_simple
    else:
        hi_f = (
            -42.379
            + 2.04901523 * t_f
            + 10.14333127 * rh
            - 0.22475541 * t_f * rh
            - 6.83783e-3 * (t_f ** 2)
            - 5.481717e-2 * (rh ** 2)
            + 1.22874e-3 * (t_f ** 2) * rh
            + 8.5282e-4 * t_f * (rh ** 2)
            - 1.99e-6 * (t_f ** 2) * (rh ** 2)
        )
        if rh < 13.0 and 80.0 <= t_f <= 112.0:
            hi_f -= ((13.0 - rh) / 4.0) * (((17.0 - abs(t_f - 95.0)) / 17.0) ** 0.5)
        elif rh > 85.0 and 80.0 <= t_f <= 87.0:
            hi_f += ((rh - 85.0) / 10.0) * ((87.0 - t_f) / 5.0)

    return round((hi_f - 32.0) * 5.0 / 9.0, 5)


def calculate_heat_index_c(temp_c: Optional[float], humidity_pct: Optional[float]) -> Optional[float]:
    val = compute_heat_index_c(temp_c, humidity_pct)
    return round(val, 2) if val is not None else None


# ----------------------------------------------------------------------------
# Live environment normalisation
# ----------------------------------------------------------------------------
def normalize_environment(indoor_data: Optional[dict], outdoor_data: Optional[dict]) -> dict:
    indoor_data = indoor_data if isinstance(indoor_data, dict) else {}
    outdoor_data = outdoor_data if isinstance(outdoor_data, dict) else {}

    indoor_temp = pick_float(indoor_data, ["temperature", "suhu", "indoor_temp", "indoor_temperature", "room_temp"])
    indoor_humidity = pick_float(indoor_data, ["humidity", "kelembapan", "indoor_humidity", "room_humidity"])
    indoor_hi = pick_float(indoor_data, ["heat_index", "indoor_heat_index", "hi_indoor"])
    if indoor_hi is None:
        indoor_hi = calculate_heat_index_c(indoor_temp, indoor_humidity)

    outdoor_temp = pick_float(outdoor_data, ["temperature", "outdoor_temp", "outdoor_temp_c", "outdoor_temperature", "suhu_luar", "temp"])
    if outdoor_temp is None:
        outdoor_temp = pick_float(indoor_data, ["suhu_luar", "outdoor_temp", "outdoor_temperature"])

    outdoor_humidity = pick_float(outdoor_data, ["humidity", "outdoor_humidity", "outdoor_humidity_pct", "kelembapan_luar"])
    if outdoor_humidity is None:
        outdoor_humidity = pick_float(indoor_data, ["kelembapan_luar", "outdoor_humidity"])

    outdoor_hi = pick_float(outdoor_data, ["heat_index", "outdoor_heat_index", "outdoor_heat_index_c", "hi_outdoor"])
    if outdoor_hi is None:
        outdoor_hi = pick_float(indoor_data, ["heat_index_luar", "outdoor_heat_index"])
    if outdoor_hi is None:
        outdoor_hi = calculate_heat_index_c(outdoor_temp, outdoor_humidity)

    return {
        "temperature": round(indoor_temp, 2) if indoor_temp is not None else None,
        "humidity": round(indoor_humidity, 2) if indoor_humidity is not None else None,
        "heat_index": indoor_hi,
        "classification": classify_heat_index(indoor_hi),
        "indoor": {
            "temperature": round(indoor_temp, 2) if indoor_temp is not None else None,
            "humidity": round(indoor_humidity, 2) if indoor_humidity is not None else None,
            "heat_index": indoor_hi,
            "classification": classify_heat_index(indoor_hi),
        },
        "outdoor": {
            "temperature": round(outdoor_temp, 2) if outdoor_temp is not None else None,
            "humidity": round(outdoor_humidity, 2) if outdoor_humidity is not None else None,
            "heat_index": outdoor_hi,
            "classification": classify_heat_index(outdoor_hi),
        },
        "relay_state": indoor_data.get("relay_state", 0),
        "tarikh": indoor_data.get("date", indoor_data.get("tarikh", "-")),
        "masa": indoor_data.get("time_MYT", indoor_data.get("masa_MYT", indoor_data.get("masa", "-"))),
        "smartplug_alert": classify_heat_index(indoor_hi) == "Hot",
        "telegram_bot_url": TELEGRAM_BOT_URL,
        "data_source": "live" if (indoor_data or outdoor_data) else "unavailable",
    }


def parse_record_datetime(record: dict, key_path: str = "") -> Optional[datetime]:
    date_value = record.get("date", record.get("tarikh"))
    time_value = record.get("time_MYT", record.get("masa_MYT", record.get("time", record.get("masa"))))
    if isinstance(date_value, str) and isinstance(time_value, str):
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                return datetime.strptime(f"{date_value.strip()} {time_value.strip()}", fmt)
            except ValueError:
                pass
    for key in ("timestamp", "generated_at", "datetime", "time_MYT", "time", "masa_MYT"):
        value = record.get(key)
        if isinstance(value, (int, float)):
            try:
                ts = value / 1000.0 if value > 1e11 else value
                return datetime.fromtimestamp(ts, SGT).replace(tzinfo=None)
            except (ValueError, OSError):
                pass
        if isinstance(value, str):
            candidate = value.strip().replace("Z", "+00:00")
            for fmt in (None, "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M"):
                try:
                    dt = datetime.fromisoformat(candidate) if fmt is None else datetime.strptime(candidate, fmt)
                    return to_local_naive(dt)
                except ValueError:
                    continue
    pieces = [p for p in key_path.split("/") if p]
    if len(pieces) >= 2:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                return datetime.strptime(f"{pieces[-2]} {pieces[-1]}", fmt)
            except ValueError:
                pass
    return None


def flatten_sensor_records(node: Any, path: str = "") -> list:
    records = []
    if isinstance(node, dict):
        if any(k in node for k in ("temperature", "humidity", "suhu", "outdoor_temp", "outdoor_temp_c", "temp")):
            row = dict(node)
            row["_path"] = path
            row["_datetime"] = parse_record_datetime(row, path)
            records.append(row)
        else:
            for key, value in node.items():
                records.extend(flatten_sensor_records(value, f"{path}/{key}"))
    elif isinstance(node, list):
        for idx, value in enumerate(node):
            records.extend(flatten_sensor_records(value, f"{path}/{idx}"))
    return records


def flatten_forecast_records(node: Any, path: str = "") -> list:
    records = []
    if isinstance(node, dict):
        if isinstance(node.get("horizons"), list) or any(
            k in node for k in ("indoor_temp_c", "predicted_temp", "temperature", "outdoor_temp_c")
        ):
            row = dict(node)
            row["_path"] = path
            row["_datetime"] = parse_record_datetime(row, path)
            records.append(row)
        else:
            for key, value in node.items():
                records.extend(flatten_forecast_records(value, f"{path}/{key}"))
    elif isinstance(node, list):
        for idx, value in enumerate(node):
            records.extend(flatten_forecast_records(value, f"{path}/{idx}"))
    return records


def extract_metrics(record: dict, env: str) -> dict:
    if env == "indoor":
        temp = pick_float(record, ["temperature", "indoor_temp_c", "indoor_temp", "suhu", "predicted_temp"])
        hum = pick_float(record, ["humidity", "indoor_humidity_pct", "indoor_humidity", "kelembapan"])
        hi = pick_float(record, ["heat_index", "indoor_heat_index", "indoor_heat_index_c"])
    else:
        temp = pick_float(record, ["temperature", "outdoor_temp_c", "outdoor_temp", "outdoor_temperature", "suhu_luar", "temp"])
        hum = pick_float(record, ["humidity", "outdoor_humidity_pct", "outdoor_humidity", "kelembapan_luar"])
        hi = pick_float(record, ["heat_index", "outdoor_heat_index_c", "outdoor_heat_index", "heat_index_luar"])
    if hi is None:
        hi = calculate_heat_index_c(temp, hum)
    return {
        "temperature_c": round(temp, 2) if temp is not None else None,
        "humidity_pct": round(hum, 2) if hum is not None else None,
        "heat_index_c": round(hi, 2) if hi is not None else None,
    }


def generate_7day_forecast(records: list, env: str, fallback_live: Optional[dict] = None) -> list:
    usable = []
    for r in records:
        m = extract_metrics(r, env)
        if any(v is not None for v in m.values()):
            usable.append((r.get("_datetime"), m))

    daily_vals: list = []
    dated = [(dt, m) for dt, m in usable if dt is not None]
    if dated:
        grouped: dict = {}
        for dt, m in dated:
            d = dt.date()
            grouped.setdefault(d, {"temperature_c": [], "humidity_pct": []})
            if m["temperature_c"] is not None:
                grouped[d]["temperature_c"].append(m["temperature_c"])
            if m["humidity_pct"] is not None:
                grouped[d]["humidity_pct"].append(m["humidity_pct"])
        for d in sorted(grouped)[-7:]:
            t_list = grouped[d]["temperature_c"]
            h_list = grouped[d]["humidity_pct"]
            daily_vals.append({
                "temperature_c": statistics.mean(t_list) if t_list else None,
                "humidity_pct": statistics.mean(h_list) if h_list else None,
            })
    elif usable:
        t_list = [m["temperature_c"] for _, m in usable if m["temperature_c"] is not None]
        h_list = [m["humidity_pct"] for _, m in usable if m["humidity_pct"] is not None]
        if t_list or h_list:
            daily_vals.append({
                "temperature_c": statistics.mean(t_list) if t_list else None,
                "humidity_pct": statistics.mean(h_list) if h_list else None,
            })
    elif fallback_live:
        m = extract_metrics(fallback_live, env)
        if m["temperature_c"] is not None or m["humidity_pct"] is not None:
            daily_vals.append({"temperature_c": m["temperature_c"], "humidity_pct": m["humidity_pct"]})

    if not daily_vals:
        return []

    t_series = [x["temperature_c"] for x in daily_vals if x["temperature_c"] is not None]
    h_series = [x["humidity_pct"] for x in daily_vals if x["humidity_pct"] is not None]

    base_t = statistics.mean(t_series[-3:]) if t_series else None
    base_h = statistics.mean(h_series[-3:]) if h_series else None
    slope_t = ((t_series[-1] - t_series[0]) / max(1, len(t_series) - 1)) if len(t_series) >= 2 else 0.0
    slope_h = ((h_series[-1] - h_series[0]) / max(1, len(h_series) - 1)) if len(h_series) >= 2 else 0.0
    slope_t = max(-0.2, min(0.2, slope_t))
    slope_h = max(-0.8, min(0.8, slope_h))

    forecast_7d = []
    today = now_local().date()
    for day_offset in range(1, 8):
        target_date = today + timedelta(days=day_offset)
        wave = math.sin(day_offset * 0.9) * 0.25
        pred_t = round(base_t + (slope_t * day_offset * 0.35) + wave, 2) if base_t is not None else None
        pred_h = round(max(0.0, min(100.0, base_h + (slope_h * day_offset * 0.35) - wave * 1.5)), 2) if base_h is not None else None
        pred_hi = calculate_heat_index_c(pred_t, pred_h)
        forecast_7d.append({
            "day": f"Day {day_offset}",
            "date": target_date.strftime("%d %b"),
            "iso_date": target_date.isoformat(),
            "temperature_c": pred_t,
            "humidity_pct": pred_h,
            "heat_index_c": pred_hi,
        })
    return forecast_7d


# ----------------------------------------------------------------------------
# Open-Meteo (outdoor hourly forecast)
# ----------------------------------------------------------------------------
_weather_cache: Dict[str, Any] = {"ts": 0.0, "data": None}


def fetch_open_meteo(force: bool = False) -> Dict[str, Any]:
    """
    Fetch hourly temperature_2m / relative_humidity_2m (+ current) from Open-Meteo.
    Result is cached for WEATHER_CACHE_SECONDS. If the API is down but an older
    cached copy exists, the old copy is returned (flagged with "from_cache_stale").
    """
    now = time.monotonic()
    cached = _weather_cache["data"]
    if not force and cached and (now - _weather_cache["ts"]) < WEATHER_CACHE_SECONDS:
        return cached

    params = {
        "latitude": WEATHER_LATITUDE,
        "longitude": WEATHER_LONGITUDE,
        "hourly": "temperature_2m,relative_humidity_2m",
        "current": "temperature_2m,relative_humidity_2m",
        "timezone": WEATHER_TIMEZONE,
        "past_days": 1,
        "forecast_days": 2,
    }
    try:
        resp = requests.get(OPEN_METEO_URL, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        raw = resp.json()
        hourly = raw.get("hourly") or {}
        times = hourly.get("time") or []
        temps = hourly.get("temperature_2m") or []
        hums = hourly.get("relative_humidity_2m") or []

        points = []
        for i, ts in enumerate(times):
            dt = parse_iso_local(ts)
            if dt is None:
                continue
            t_c = safe_float(temps[i]) if i < len(temps) else None
            h_pct = safe_float(hums[i]) if i < len(hums) else None
            points.append({
                "time": dt.strftime("%Y-%m-%dT%H:%M"),
                "hour_key": hour_key(dt),
                "temperature_c": round(t_c, 2) if t_c is not None else None,
                "humidity_pct": round(h_pct, 2) if h_pct is not None else None,
                "heat_index_c": calculate_heat_index_c(t_c, h_pct),
            })

        cur = raw.get("current") or {}
        cur_t = safe_float(cur.get("temperature_2m"))
        cur_h = safe_float(cur.get("relative_humidity_2m"))
        cur_dt = parse_iso_local(cur.get("time"))
        current = {
            "time": cur_dt.strftime("%Y-%m-%dT%H:%M") if cur_dt else None,
            "temperature_c": cur_t,
            "humidity_pct": cur_h,
            "heat_index_c": calculate_heat_index_c(cur_t, cur_h),
        }

        data = {
            "latitude": raw.get("latitude", WEATHER_LATITUDE),
            "longitude": raw.get("longitude", WEATHER_LONGITUDE),
            "timezone": raw.get("timezone", WEATHER_TIMEZONE),
            "fetched_at": now_local().strftime("%Y-%m-%dT%H:%M:%S"),
            "current": current,
            "points": points,
            "from_cache_stale": False,
        }
        _weather_cache["data"] = data
        _weather_cache["ts"] = now
        return data
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
        if cached:
            stale = dict(cached)
            stale["from_cache_stale"] = True
            return stale
        raise


def _point_view(p: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not p:
        return None
    return {
        "time": p.get("time"),
        "temperature_c": p.get("temperature_c"),
        "humidity_pct": p.get("humidity_pct"),
        "heat_index_c": p.get("heat_index_c"),
        "horizon_min": p.get("horizon_min"),
    }


def build_hourly_payload(hours: int = 24) -> Dict[str, Any]:
    """
    Hourly future prediction for Section 1.
      - INDOOR  : Firebase forecast_logs (latest entry, horizons +60/+120/+180 min)
      - OUTDOOR : Open-Meteo hourly temperature_2m + relative_humidity_2m
      - Heat Index is computed with the Rothfusz equation for both.
    """
    hours = max(1, min(int(hours), 48))
    errors: List[str] = []
    now = now_local()
    start = now.replace(minute=0, second=0, microsecond=0)
    start_key = hour_key(start)
    end_key = hour_key(start + timedelta(hours=hours))

    # ---- Indoor: forecast_logs -------------------------------------------------
    indoor: Dict[str, Any] = {
        "source": "firebase:forecast_logs",
        "generated_at": None,
        "age_minutes": None,
        "stale": True,
        "model": {},
        "points": [],
    }
    latest = None
    try:
        latest = latest_forecast_entry(get_recent_forecast_logs(days=2))
    except requests.RequestException as exc:
        errors.append(f"forecast_logs: {exc}")

    if latest:
        gen_dt = parse_iso_local(latest.get("generated_at"))
        indoor["generated_at"] = gen_dt.strftime("%Y-%m-%dT%H:%M:%S") if gen_dt else None
        indoor["age_minutes"] = int((now - gen_dt).total_seconds() // 60) if gen_dt else None
        indoor["model"] = latest.get("model") if isinstance(latest.get("model"), dict) else {}

        horizons = [h for h in (latest.get("horizons") or []) if isinstance(h, dict)]
        horizons.sort(key=lambda h: safe_float(h.get("horizon_min")) or 0.0)
        for h in horizons:
            horizon_min = safe_float(h.get("horizon_min"))
            h_dt = parse_iso_local(h.get("time"))
            if h_dt is None and gen_dt is not None and horizon_min is not None:
                h_dt = gen_dt + timedelta(minutes=horizon_min)
            if h_dt is None:
                continue
            t_c = safe_float(h.get("indoor_temp_c"))
            h_pct = safe_float(h.get("indoor_humidity_pct"))
            if t_c is None and h_pct is None:
                continue
            indoor["points"].append({
                "time": h_dt.strftime("%Y-%m-%dT%H:%M"),
                "hour_key": hour_key(round_to_hour(h_dt)),
                "horizon_min": int(horizon_min) if horizon_min is not None else None,
                "temperature_c": round(t_c, 2) if t_c is not None else None,
                "humidity_pct": round(h_pct, 2) if h_pct is not None else None,
                "heat_index_c": calculate_heat_index_c(t_c, h_pct),
            })
        if indoor["points"]:
            last_time = max(parse_iso_local(p["time"]) for p in indoor["points"])
            indoor["stale"] = last_time < now
    else:
        errors.append("forecast_logs: no forecast entries found")

    # ---- Outdoor: Open-Meteo ---------------------------------------------------
    outdoor: Dict[str, Any] = {
        "source": "open-meteo",
        "latitude": WEATHER_LATITUDE,
        "longitude": WEATHER_LONGITUDE,
        "timezone": WEATHER_TIMEZONE,
        "fetched_at": None,
        "current": None,
        "from_cache_stale": False,
        "points": [],
    }
    outdoor_all: Dict[str, Dict[str, Any]] = {}
    try:
        weather = fetch_open_meteo()
        outdoor["latitude"] = weather["latitude"]
        outdoor["longitude"] = weather["longitude"]
        outdoor["timezone"] = weather["timezone"]
        outdoor["fetched_at"] = weather["fetched_at"]
        outdoor["current"] = weather["current"]
        outdoor["from_cache_stale"] = weather.get("from_cache_stale", False)
        outdoor_all = {p["hour_key"]: p for p in weather["points"]}
        outdoor["points"] = [p for p in weather["points"] if start_key <= p["hour_key"] < end_key]
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError) as exc:
        errors.append(f"open-meteo: {exc}")

    # ---- Merge into one hourly table ------------------------------------------
    rows: Dict[str, Dict[str, Any]] = {}
    for p in outdoor["points"]:
        rows[p["hour_key"]] = {"hour_key": p["hour_key"], "indoor": None, "outdoor": p}
    for p in indoor["points"]:
        row = rows.setdefault(
            p["hour_key"],
            {"hour_key": p["hour_key"], "indoor": None, "outdoor": outdoor_all.get(p["hour_key"])},
        )
        row["indoor"] = p

    hourly = []
    for key in sorted(rows.keys()):
        row = rows[key]
        dt = datetime.strptime(key, "%Y-%m-%dT%H:00")
        hourly.append({
            "hour_key": key,
            "label": dt.strftime("%H:%M") if dt.date() == now.date() else dt.strftime("%d %b %H:%M"),
            "is_now": key == start_key,
            "indoor": _point_view(row["indoor"]),
            "outdoor": _point_view(row["outdoor"]),
        })

    return {
        "status": "success",
        "generated_at": now.strftime("%Y-%m-%dT%H:%M:%S"),
        "timezone": WEATHER_TIMEZONE,
        "hours": hours,
        "indoor": indoor,
        "outdoor": outdoor,
        "hourly": hourly,
        "errors": errors,
    }


# ----------------------------------------------------------------------------
# Thermal crossover (Section 2)
# ----------------------------------------------------------------------------
def _format_label(iso_or_time: str) -> str:
    if not iso_or_time:
        return "--:--"
    if "T" in iso_or_time:
        return iso_or_time.split("T", 1)[1][:5]
    return iso_or_time[:5]


def _outdoor_rh_for(ts: str, lookup: Optional[Dict[str, float]], fallback: Optional[float]) -> Optional[float]:
    """Use the Open-Meteo humidity for that hour when we have it, else the latest live humidity."""
    if lookup:
        dt = parse_iso_local(ts)
        if dt is not None:
            value = lookup.get(hour_key(round_to_hour(dt)))
            if value is not None:
                return value
    return fallback


def _build_crossover_series(
    forecast_live: Dict[str, Any],
    forecast_logs: Dict[str, Any],
    outdoor_live: Dict[str, Any],
    limit: int = 36,
    outdoor_rh_lookup: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Collect chronological indoor vs. outdoor thermal crossover points from Firebase JSON."""
    raw_entries: List[Dict[str, Any]] = []

    if isinstance(forecast_logs, dict):
        for date_key in sorted(forecast_logs.keys()):
            day_bucket = forecast_logs[date_key]
            if not isinstance(day_bucket, dict):
                continue
            for time_key in sorted(day_bucket.keys()):
                entry = day_bucket[time_key]
                if isinstance(entry, dict):
                    raw_entries.append(entry)

    if isinstance(forecast_live, dict) and forecast_live:
        raw_entries.append(forecast_live)

    outdoor_rh_ref = safe_float(outdoor_live.get("humidity")) if isinstance(outdoor_live, dict) else None
    points: List[Dict[str, Any]] = []
    seen_keys = set()

    for entry in raw_entries:
        tc = entry.get("thermal_crossover")
        tc = tc if isinstance(tc, dict) else {}
        horizons = entry.get("horizons") or []
        h0 = horizons[0] if horizons and isinstance(horizons[0], dict) else {}

        if tc.get("found") and tc.get("indoor_temp_c") is not None and tc.get("outdoor_temp_c") is not None:
            ts = tc.get("time") or entry.get("generated_at") or ""
            if ts in seen_keys:
                continue
            seen_keys.add(ts)
            in_t = float(tc["indoor_temp_c"])
            out_t = float(tc["outdoor_temp_c"])
            in_rh = h0.get("indoor_humidity_pct")
            points.append({
                "timestamp": ts,
                "label": _format_label(ts),
                "found": True,
                "minutes_from_now": tc.get("minutes_from_now", 0),
                "indoor_temp_c": round(in_t, 2),
                "outdoor_temp_c": round(out_t, 2),
                "temp_delta_c": round(in_t - out_t, 2),
                "indoor_heat_index_c": compute_heat_index_c(in_t, in_rh),
                "outdoor_heat_index_c": compute_heat_index_c(out_t, _outdoor_rh_for(ts, outdoor_rh_lookup, outdoor_rh_ref)),
            })
        else:
            ts = entry.get("generated_at") or ""
            if not ts or ts in seen_keys:
                continue
            seen_keys.add(ts)
            in_t = safe_float(h0.get("indoor_temp_c"))
            out_t = safe_float(h0.get("outdoor_temp_c"))
            if in_t is None or out_t is None:
                continue
            points.append({
                "timestamp": ts,
                "label": _format_label(ts),
                "found": False,
                "minutes_from_now": None,
                "indoor_temp_c": round(in_t, 2),
                "outdoor_temp_c": round(out_t, 2),
                "temp_delta_c": round(in_t - out_t, 2),
                "indoor_heat_index_c": compute_heat_index_c(in_t, h0.get("indoor_humidity_pct")),
                "outdoor_heat_index_c": compute_heat_index_c(out_t, _outdoor_rh_for(ts, outdoor_rh_lookup, outdoor_rh_ref)),
            })

    points.sort(key=lambda item: item["timestamp"])
    trimmed = points[-limit:]

    # "latest" falls back to the newest log entry when no separate live entry is supplied
    latest_entry = forecast_live if (isinstance(forecast_live, dict) and forecast_live) else (raw_entries[-1] if raw_entries else {})
    latest_tc = latest_entry.get("thermal_crossover") if isinstance(latest_entry.get("thermal_crossover"), dict) else {}

    horizon_points: List[Dict[str, Any]] = []
    for h in latest_entry.get("horizons") or []:
        if not isinstance(h, dict):
            continue
        in_t = safe_float(h.get("indoor_temp_c"))
        out_t = safe_float(h.get("outdoor_temp_c"))
        in_rh = h.get("indoor_humidity_pct")
        if in_t is None or out_t is None:
            continue
        h_time = h.get("time", "")
        horizon_points.append({
            "horizon_min": h.get("horizon_min"),
            "label": f"+{h.get('horizon_min')}m ({_format_label(h_time)})",
            "indoor_temp_c": round(in_t, 2),
            "outdoor_temp_c": round(out_t, 2),
            "temp_delta_c": round(in_t - out_t, 2),
            "indoor_heat_index_c": compute_heat_index_c(in_t, in_rh),
            "outdoor_heat_index_c": compute_heat_index_c(out_t, _outdoor_rh_for(h_time, outdoor_rh_lookup, outdoor_rh_ref)),
        })

    return {
        "latest": latest_tc,
        "warnings": latest_entry.get("warnings") or [],
        "model": latest_entry.get("model") or {},
        "timeline": trimmed,
        "horizons": horizon_points,
    }


# ----------------------------------------------------------------------------
# Legacy prediction payload (/prediction-data)
# ----------------------------------------------------------------------------
def build_prediction_payload() -> dict:
    errors = []
    nodes_data = {}
    for key, path in FIREBASE_NODES.items():
        try:
            nodes_data[key] = firebase_get(path)
        except requests.RequestException as exc:
            nodes_data[key] = None
            errors.append(f"{key}: {exc}")

    indoor_live = nodes_data["indoor_live"]
    outdoor_live = nodes_data["outdoor_live"]
    outdoor_logs_raw = nodes_data["outdoor_logs"]
    forecast_logs_raw = nodes_data["forecast_logs"]

    current = normalize_environment(indoor_live, outdoor_live)
    outdoor_records = flatten_sensor_records(outdoor_logs_raw)
    forecast_records = flatten_forecast_records(forecast_logs_raw)

    indoor_actual_series = []
    indoor_pred_series = []

    for idx, rec in enumerate(forecast_records[-24:]):
        dt = rec.get("_datetime")
        base_label = dt.strftime("%d %b %H:%M") if dt else f"Log {idx + 1}"

        actual_t = pick_float(rec, ["current_indoor_temp_c", "actual_temp", "temperature", "indoor_temp"])
        if actual_t is not None:
            indoor_actual_series.append({"label": base_label, "temperature_c": round(actual_t, 2)})

        if isinstance(rec.get("horizons"), list):
            for h in rec["horizons"]:
                if isinstance(h, dict):
                    h_label = str(h.get("time") or f"{base_label} (+{h.get('horizon_min', '?')}m)")
                    h_temp = pick_float(h, ["indoor_temp_c", "temperature", "predicted_temp"])
                    if h_temp is not None:
                        indoor_pred_series.append({"label": h_label, "temperature_c": round(h_temp, 2)})
        else:
            p_temp = pick_float(rec, ["indoor_temp_c", "predicted_temp", "temperature"])
            if p_temp is not None:
                indoor_pred_series.append({"label": base_label, "temperature_c": round(p_temp, 2)})

    if current["indoor"]["temperature"] is not None:
        live_label = current["masa"] if current["masa"] != "-" else "Live Now"
        indoor_actual_series.append({
            "label": f"Live ({live_label})",
            "temperature_c": current["indoor"]["temperature"],
        })

    indoor_source_records = []
    if isinstance(indoor_live, dict):
        indoor_source_records.append(indoor_live)
    for rec in forecast_records:
        if isinstance(rec.get("horizons"), list) and rec["horizons"]:
            h0 = rec["horizons"][0]
            if isinstance(h0, dict):
                row = dict(h0)
                row["_datetime"] = rec.get("_datetime")
                indoor_source_records.append(row)
        else:
            indoor_source_records.append(rec)

    indoor_7day = generate_7day_forecast(indoor_source_records, "indoor", fallback_live=indoor_live)
    outdoor_7day = generate_7day_forecast(outdoor_records, "outdoor", fallback_live=outdoor_live)

    io_comparison = []
    for idx, rec in enumerate(outdoor_records[-20:]):
        dt = rec.get("_datetime")
        label = dt.strftime("%d %b %H:%M") if dt else f"Pt {idx + 1}"
        out_m = extract_metrics(rec, "outdoor")
        in_m = extract_metrics(rec, "indoor")
        if in_m["temperature_c"] is None:
            in_m = {
                "temperature_c": current["indoor"]["temperature"],
                "humidity_pct": current["indoor"]["humidity"],
                "heat_index_c": current["indoor"]["heat_index"],
            }
        io_comparison.append({
            "label": label,
            "indoor_temp": in_m["temperature_c"],
            "outdoor_temp": out_m["temperature_c"],
            "indoor_humidity": in_m["humidity_pct"],
            "outdoor_humidity": out_m["humidity_pct"],
            "indoor_hi": in_m["heat_index_c"],
            "outdoor_hi": out_m["heat_index_c"],
        })

    io_comparison.append({
        "label": "Live Now",
        "indoor_temp": current["indoor"]["temperature"],
        "outdoor_temp": current["outdoor"]["temperature"],
        "indoor_humidity": current["indoor"]["humidity"],
        "outdoor_humidity": current["outdoor"]["humidity"],
        "indoor_hi": current["indoor"]["heat_index"],
        "outdoor_hi": current["outdoor"]["heat_index"],
    })

    # forecast_logs is {date: {time: entry}} so the newest entry must be located explicitly
    latest_entry = latest_forecast_entry(forecast_logs_raw) if isinstance(forecast_logs_raw, dict) else None
    crossover_data = _build_crossover_series(
        forecast_live=latest_entry or {},
        forecast_logs=forecast_logs_raw if isinstance(forecast_logs_raw, dict) else {},
        outdoor_live=outdoor_live if isinstance(outdoor_live, dict) else {},
        limit=36,
    )

    return {
        "status": "success",
        "current": current,
        "seven_day": {"indoor": indoor_7day, "outdoor": outdoor_7day},
        "indoor_realtime_vs_prediction": {
            "realtime": indoor_actual_series[-20:],
            "prediction": indoor_pred_series[-20:],
        },
        "indoor_vs_outdoor": io_comparison,
        "crossover": crossover_data,
        "errors": errors,
    }


def fetch_environment_snapshot() -> dict:
    errors = []
    indoor_live = None
    outdoor_live = None
    try:
        indoor_live = firebase_get(FIREBASE_NODES["indoor_live"])
    except requests.RequestException as exc:
        errors.append(f"live_status failed: {exc}")
    try:
        outdoor_live = firebase_get(FIREBASE_NODES["outdoor_live"])
    except requests.RequestException as exc:
        errors.append(f"outdoor_live failed: {exc}")

    if not indoor_live and not outdoor_live:
        raise RuntimeError("Firebase live_status and outdoor_live are empty or unreachable. " + " | ".join(errors))

    snapshot = normalize_environment(indoor_live, outdoor_live)
    snapshot["data_errors"] = errors
    return snapshot


def call_deepseek_chat(system_instruction: str, user_message: str, history: list) -> str:
    if not DEEPSEEK_API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY is missing in Render environment variables.")
    response = requests.post(
        DEEPSEEK_API_URL,
        headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": DEEPSEEK_MODEL,
            "messages": [
                {"role": "system", "content": system_instruction},
                *history,
                {"role": "user", "content": user_message},
            ],
            "temperature": 0.4,
            "max_tokens": 500,
        },
        timeout=25,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


class HistoryMessage(BaseModel):
    role: str
    # NOTE: no max_length here. Previously a bot reply longer than 800 chars in the
    # history made FastAPI reject the whole request with HTTP 422. We truncate instead.
    content: str = ""


class ChatRequest(BaseModel):
    user_message: str = Field(min_length=1, max_length=MAX_USER_CHARS)
    language: str = DEFAULT_LANGUAGE
    history: List[HistoryMessage] = Field(default_factory=list)


def clean_history(history: List[HistoryMessage]) -> list:
    cleaned = []
    for message in history[-MAX_HISTORY_MESSAGES:]:
        content = (message.content or "").strip()[:MAX_HISTORY_CHARS]
        if content:
            role = "assistant" if message.role in ("assistant", "bot") else "user"
            cleaned.append({"role": role, "content": content})
    return cleaned


# ----------------------------------------------------------------------------
# Routes
# (plain `def` so FastAPI runs the blocking `requests` calls in a worker thread
#  instead of freezing the async event loop)
# ----------------------------------------------------------------------------
@app.api_route("/", methods=["GET", "HEAD"])
async def root():
    return {"service": "Smart Thermal Hostel API", "status": "ok", "version": "4.1.0"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/live-data")
def get_live_data():
    try:
        return {"status": "success", "data": fetch_environment_snapshot()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/prediction-data")
def get_prediction_data():
    try:
        return build_prediction_payload()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction processing error: {exc}")


@app.get("/api/hourly-forecast")
def get_hourly_forecast(hours: int = 24) -> Dict[str, Any]:
    """Section 1 hourly forecast: indoor = forecast_logs, outdoor = Open-Meteo."""
    try:
        return build_hourly_payload(hours)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Hourly forecast error: {exc}")


@app.get("/api/dashboard")
def get_dashboard(limit: int = 36) -> Dict[str, Any]:
    errors: List[str] = []

    def safe_node(key: str) -> Any:
        try:
            return firebase_get(FIREBASE_NODES[key])
        except requests.RequestException as exc:
            errors.append(f"{key}: {exc}")
            return None

    indoor = safe_node("indoor_live")
    outdoor = safe_node("outdoor_live")
    comparison = safe_node("live_comparison")
    try:
        forecast_logs = get_recent_forecast_logs(days=2)
    except requests.RequestException as exc:
        errors.append(f"forecast_logs: {exc}")
        forecast_logs = {}

    if indoor is None and outdoor is None and not forecast_logs:
        raise HTTPException(status_code=502, detail="Firebase fetch error: " + " | ".join(errors))

    indoor = indoor if isinstance(indoor, dict) else {}
    outdoor = outdoor if isinstance(outdoor, dict) else {}
    comparison = comparison if isinstance(comparison, dict) else {}

    norm = normalize_environment(indoor, outdoor)
    in_t = norm["indoor"]["temperature"]
    out_t = norm["outdoor"]["temperature"]
    in_hi = norm["indoor"]["heat_index"]
    out_hi = norm["outdoor"]["heat_index"]
    hi_diff = round(float(in_hi) - float(out_hi), 5) if in_hi is not None and out_hi is not None else safe_float(comparison.get("hi_difference"))
    temp_diff = round(float(in_t) - float(out_t), 2) if in_t is not None and out_t is not None else None

    # live_status has no relay_state field; the real relay/control info lives in live_comparison
    relay_raw = comparison.get("relay_state", norm["relay_state"])
    relay_on = str(relay_raw).strip().upper() in ("1", "ON", "TRUE")
    default_decision = (
        "Outdoor cooler than indoor — cross-ventilation favorable."
        if (temp_diff is not None and temp_diff > 0)
        else "Outdoor warmer or equal — keep room enclosed / fan per threshold."
    )

    section1 = {
        "indoor": {
            "temperature": in_t,
            "humidity": norm["indoor"]["humidity"],
            "heat_index": in_hi,
            "status": norm["indoor"]["classification"] or classify_thermal_tier(in_hi),
            "date": norm["tarikh"],
            "time_MYT": norm["masa"],
        },
        "outdoor": {
            "temperature": out_t,
            "humidity": norm["outdoor"]["humidity"],
            "heat_index": out_hi,
            "status": norm["outdoor"]["classification"] or classify_thermal_tier(out_hi),
            "date": outdoor.get("date", norm["tarikh"]),
            "time_MYT": outdoor.get("time_MYT", norm["masa"]),
        },
        "comparison": {
            "hi_difference": hi_diff,
            "temp_difference": temp_diff,
            "control_mode": comparison.get("control_mode") or "AUTO",
            "relay_state": "ON" if relay_on else "OFF",
            "decision": comparison.get("decision") or default_decision,
        },
    }

    # Humidity per hour from Open-Meteo makes the outdoor Heat Index in Section 2 more accurate
    rh_lookup: Dict[str, float] = {}
    try:
        weather = fetch_open_meteo()
        rh_lookup = {p["hour_key"]: p["humidity_pct"] for p in weather["points"] if p.get("humidity_pct") is not None}
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError) as exc:
        errors.append(f"open-meteo: {exc}")

    section2 = _build_crossover_series(
        forecast_live={},
        forecast_logs=forecast_logs,
        outdoor_live=outdoor,
        limit=max(6, min(limit, 120)),
        outdoor_rh_lookup=rh_lookup,
    )

    return {"section1": section1, "section2": section2, "errors": errors}


@app.post("/chat")
def chat_with_advisor(data: ChatRequest):
    try:
        env = fetch_environment_snapshot()
        indoor, outdoor = env["indoor"], env["outdoor"]
        language = resolve_language(data.language)
        system_instruction = (
            "You are the AI Study Environment Chatbot for Smart Thermal Hostel. "
            f"Indoor: temperature {indoor['temperature']} C, humidity {indoor['humidity']}%, "
            f"heat index {indoor['heat_index']} C, classification {indoor['classification']}. "
            f"Outdoor: temperature {outdoor['temperature']} C, humidity {outdoor['humidity']}%, "
            f"heat index {outdoor['heat_index']} C, classification {outdoor['classification']}. "
            "Classify heat index strictly as: Cold <24 C, Comfortable >=24 C and <35 C, Hot >=35 C. "
            "Never invent unavailable values. Answer directly in 2-4 concise sentences without markdown asterisks. "
            "Reply entirely in " + LANGUAGE_NAMES[language] + "."
        )
        raw_answer = call_deepseek_chat(
            system_instruction,
            data.user_message.strip()[:MAX_USER_CHARS],
            clean_history(data.history),
        )
        answer = re.sub(r"\*+", "", raw_answer).strip()
        return {
            "status": "success",
            "advice": answer,
            "language": language,
            "simulated_room_conditions": env,
        }
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"External API error: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
