import bisect
import math
import os
import re
import statistics
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Smart Thermal Hostel API", version="5.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

FIREBASE_BASE_URL = os.getenv(
    "FIREBASE_BASE_URL",
    "https://workshop-2-b62ed-default-rtdb.asia-southeast1.firebasedatabase.app",
).rstrip("/")
FIREBASE_AUTH = os.getenv("FIREBASE_AUTH", "").strip()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_LATITUDE = float(os.getenv("WEATHER_LATITUDE", "2.3183"))
WEATHER_LONGITUDE = float(os.getenv("WEATHER_LONGITUDE", "102.3183"))
WEATHER_TIMEZONE = "Asia/Singapore"
ARCHIVE_CACHE_SECONDS = 1800
FORECAST_CACHE_SECONDS = 600

SGT = timezone(timedelta(hours=8))

FIREBASE_NODES = {
    "indoor_live": "/live_status.json",
    "outdoor_live": "/outdoor_live.json",
    "live_comparison": "/live_comparison.json",
    "forecast_live": "/forecast_live.json",
    "forecast_logs": "/forecast_logs.json",
    "outdoor_logs": "/outdoor_logs.json",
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
MAX_FORECAST_AGE_MIN = int(os.getenv("MAX_FORECAST_AGE_MIN", "90"))
REQUEST_TIMEOUT = 10

FORECAST_HORIZONS = (60, 120, 180)
SENSOR_PAIR_TOLERANCE_S = 180
CROSSING_DEADBAND = 0.25
MIN_CROSSING_GAP_MIN = 30.0

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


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


def valid_date(value: Optional[str]) -> Optional[str]:
    if not value or not DATE_RE.match(value):
        return None
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return None
    return value


def firebase_get(node: str, extra_params: Optional[dict] = None) -> Any:
    params: Dict[str, Any] = {}
    if FIREBASE_AUTH:
        params["auth"] = FIREBASE_AUTH
    if extra_params:
        params.update(extra_params)
    response = requests.get(f"{FIREBASE_BASE_URL}{node}", params=params or None, timeout=REQUEST_TIMEOUT)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


def list_forecast_dates() -> List[str]:
    data = firebase_get(FIREBASE_NODES["forecast_logs"], {"shallow": "true"})
    if not isinstance(data, dict):
        return []
    return sorted(k for k in data.keys() if valid_date(k))


def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "" or str(value).lower() == "null":
            return None
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def pick_float(data: dict, keys: list) -> Optional[float]:
    if not isinstance(data, dict):
        return None
    for key in keys:
        if key in data:
            value = safe_float(data.get(key))
            if value is not None:
                return value
    return None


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


def compute_heat_index_c(temp_c: Optional[float], humidity_pct: Optional[float]) -> Optional[float]:
    temp_c = safe_float(temp_c)
    humidity_pct = safe_float(humidity_pct)
    if temp_c is None or humidity_pct is None:
        return None
    t_f = (temp_c * 9.0 / 5.0) + 32.0
    rh = max(0.0, min(100.0, humidity_pct))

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
    value = compute_heat_index_c(temp_c, humidity_pct)
    return round(value, 2) if value is not None else None


def round2(value: Optional[float]) -> Optional[float]:
    return round(value, 2) if value is not None else None


def normalize_environment(indoor_data: Optional[dict], outdoor_data: Optional[dict]) -> dict:
    indoor_data = indoor_data if isinstance(indoor_data, dict) else {}
    outdoor_data = outdoor_data if isinstance(outdoor_data, dict) else {}

    indoor_temp = pick_float(indoor_data, ["temperature", "suhu", "indoor_temp", "indoor_temperature", "room_temp"])
    indoor_humidity = pick_float(indoor_data, ["humidity", "kelembapan", "indoor_humidity", "room_humidity"])
    indoor_hi = pick_float(indoor_data, ["heat_index", "indoor_heat_index", "hi_indoor"])
    if indoor_hi is None:
        indoor_hi = calculate_heat_index_c(indoor_temp, indoor_humidity)

    outdoor_temp = pick_float(
        outdoor_data,
        ["temperature", "outdoor_temp", "outdoor_temp_c", "outdoor_temperature", "suhu_luar", "temp"],
    )
    if outdoor_temp is None:
        outdoor_temp = pick_float(indoor_data, ["suhu_luar", "outdoor_temp", "outdoor_temperature"])

    outdoor_humidity = pick_float(
        outdoor_data,
        ["humidity", "outdoor_humidity", "outdoor_humidity_pct", "kelembapan_luar"],
    )
    if outdoor_humidity is None:
        outdoor_humidity = pick_float(indoor_data, ["kelembapan_luar", "outdoor_humidity"])

    outdoor_hi = pick_float(
        outdoor_data,
        ["heat_index", "outdoor_heat_index", "outdoor_heat_index_c", "hi_outdoor"],
    )
    if outdoor_hi is None:
        outdoor_hi = pick_float(indoor_data, ["heat_index_luar", "outdoor_heat_index"])
    if outdoor_hi is None:
        outdoor_hi = calculate_heat_index_c(outdoor_temp, outdoor_humidity)

    return {
        "indoor": {
            "temperature": round2(indoor_temp),
            "humidity": round2(indoor_humidity),
            "heat_index": indoor_hi,
            "classification": classify_heat_index(indoor_hi),
        },
        "outdoor": {
            "temperature": round2(outdoor_temp),
            "humidity": round2(outdoor_humidity),
            "heat_index": outdoor_hi,
            "classification": classify_heat_index(outdoor_hi),
        },
        "relay_state": indoor_data.get("relay_state", 0),
        "date": indoor_data.get("date", indoor_data.get("tarikh", "")),
        "time": indoor_data.get("time_MYT", indoor_data.get("masa_MYT", indoor_data.get("masa", ""))),
    }


def read_sensor_record(record: dict) -> tuple:
    temp = pick_float(record, ["temperature", "outdoor_temp_c", "outdoor_temp", "temp"])
    humidity = pick_float(record, ["humidity", "outdoor_humidity_pct", "outdoor_humidity"])
    heat_index = pick_float(record, ["heat_index", "outdoor_heat_index_c", "outdoor_heat_index"])
    if heat_index is None:
        heat_index = calculate_heat_index_c(temp, humidity)
    return round2(temp), round2(humidity), round2(heat_index)


def fetch_environment_snapshot() -> dict:
    indoor_live = None
    outdoor_live = None
    try:
        indoor_live = firebase_get(FIREBASE_NODES["indoor_live"])
    except requests.RequestException:
        pass
    try:
        outdoor_live = firebase_get(FIREBASE_NODES["outdoor_live"])
    except requests.RequestException:
        pass
    if not indoor_live and not outdoor_live:
        raise RuntimeError("Live sensor data is unavailable right now.")
    return normalize_environment(indoor_live, outdoor_live)


_archive_cache: Dict[str, Any] = {}
_forecast_weather_cache: Dict[str, Any] = {"ts": 0.0, "data": None}


def fetch_archive_day(day: str) -> Dict[str, Dict[str, Any]]:
    now = time.monotonic()
    cached = _archive_cache.get(day)
    if cached and (now - cached[0]) < ARCHIVE_CACHE_SECONDS:
        return cached[1]

    params = {
        "latitude": WEATHER_LATITUDE,
        "longitude": WEATHER_LONGITUDE,
        "start_date": day,
        "end_date": day,
        "hourly": "temperature_2m,relative_humidity_2m",
        "timezone": WEATHER_TIMEZONE,
    }
    try:
        resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 400:
            reason = ""
            try:
                reason = str(resp.json().get("reason", ""))
            except ValueError:
                pass
            if "range" in reason.lower():
                _archive_cache[day] = (now, {})
                return {}
        resp.raise_for_status()
        hourly = resp.json().get("hourly") or {}
        times = hourly.get("time") or []
        temps = hourly.get("temperature_2m") or []
        hums = hourly.get("relative_humidity_2m") or []

        points: Dict[str, Dict[str, Any]] = {}
        for i, ts in enumerate(times):
            dt = parse_iso_local(ts)
            if dt is None:
                continue
            t_c = safe_float(temps[i]) if i < len(temps) else None
            h_pct = safe_float(hums[i]) if i < len(hums) else None
            points[hour_key(dt)] = {
                "temperature_c": round2(t_c),
                "humidity_pct": round2(h_pct),
                "heat_index_c": calculate_heat_index_c(t_c, h_pct),
            }
        _archive_cache[day] = (now, points)
        return points
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
        if cached:
            return cached[1]
        raise


def fetch_forecast_humidity() -> Dict[str, float]:
    now = time.monotonic()
    cached = _forecast_weather_cache["data"]
    if cached is not None and (now - _forecast_weather_cache["ts"]) < FORECAST_CACHE_SECONDS:
        return cached

    params = {
        "latitude": WEATHER_LATITUDE,
        "longitude": WEATHER_LONGITUDE,
        "hourly": "temperature_2m,relative_humidity_2m",
        "timezone": WEATHER_TIMEZONE,
        "past_days": 1,
        "forecast_days": 2,
    }
    try:
        resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        hourly = resp.json().get("hourly") or {}
        times = hourly.get("time") or []
        hums = hourly.get("relative_humidity_2m") or []

        humidity: Dict[str, float] = {}
        for i, ts in enumerate(times):
            dt = parse_iso_local(ts)
            value = safe_float(hums[i]) if i < len(hums) else None
            if dt is not None and value is not None:
                humidity[hour_key(dt)] = value
        _forecast_weather_cache["data"] = humidity
        _forecast_weather_cache["ts"] = now
        return humidity
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
        if cached is not None:
            return cached
        raise


def aggregate_indoor_day(day_bucket: Dict[str, Any], day: str) -> Dict[str, Dict[str, Any]]:
    acc: Dict[str, Dict[str, list]] = {}
    for time_key in sorted(day_bucket.keys()):
        entry = day_bucket[time_key]
        if not isinstance(entry, dict):
            continue
        generated = parse_iso_local(entry.get("generated_at"))
        for h in entry.get("horizons") or []:
            if not isinstance(h, dict):
                continue
            target = parse_iso_local(h.get("time"))
            minutes = safe_float(h.get("horizon_min"))
            if target is None and generated is not None and minutes is not None:
                target = generated + timedelta(minutes=minutes)
            if target is None:
                continue
            key = hour_key(round_to_hour(target))
            if not key.startswith(day):
                continue
            t_c = safe_float(h.get("indoor_temp_c"))
            h_pct = safe_float(h.get("indoor_humidity_pct"))
            if t_c is None and h_pct is None:
                continue
            bucket = acc.setdefault(key, {"t": [], "h": []})
            if t_c is not None:
                bucket["t"].append(t_c)
            if h_pct is not None:
                bucket["h"].append(h_pct)

    hours: Dict[str, Dict[str, Any]] = {}
    for key, values in acc.items():
        t_avg = statistics.mean(values["t"]) if values["t"] else None
        h_avg = statistics.mean(values["h"]) if values["h"] else None
        hours[key] = {
            "temperature_c": round2(t_avg),
            "humidity_pct": round2(h_avg),
            "heat_index_c": calculate_heat_index_c(t_avg, h_avg),
        }
    return hours


def build_hourly_history_payload(day: Optional[str] = None) -> Dict[str, Any]:
    try:
        available = list_forecast_dates()
    except requests.RequestException:
        available = []
    day = valid_date(day) or (available[-1] if available else now_local().strftime("%Y-%m-%d"))

    indoor_hours: Dict[str, Dict[str, Any]] = {}
    try:
        bucket = firebase_get(f"/forecast_logs/{day}.json")
        if isinstance(bucket, dict):
            indoor_hours = aggregate_indoor_day(bucket, day)
    except requests.RequestException:
        pass

    outdoor_hours: Dict[str, Dict[str, Any]] = {}
    outdoor_status = "pending"
    try:
        outdoor_hours = fetch_archive_day(day)
        if any(p.get("temperature_c") is not None for p in outdoor_hours.values()):
            outdoor_status = "ok"
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
        outdoor_status = "error"

    base = datetime.strptime(day, "%Y-%m-%d")
    hourly = []
    for i in range(24):
        key = hour_key(base + timedelta(hours=i))
        outdoor_point = outdoor_hours.get(key)
        if outdoor_point is not None and outdoor_point.get("temperature_c") is None and outdoor_point.get("humidity_pct") is None:
            outdoor_point = None
        hourly.append({"label": f"{i:02d}:00", "indoor": indoor_hours.get(key), "outdoor": outdoor_point})

    return {
        "date": day,
        "available_dates": available,
        "has_indoor": bool(indoor_hours),
        "outdoor_status": outdoor_status,
        "hourly": hourly,
    }


def build_live_forecast_payload() -> Dict[str, Any]:
    def unavailable(status: str, reason: str) -> Dict[str, Any]:
        return {"available": False, "status": status, "reason": reason, "points": []}

    try:
        entry = firebase_get(FIREBASE_NODES["forecast_live"])
    except requests.RequestException:
        return unavailable("error", "The forecast could not be loaded.")

    if not isinstance(entry, dict) or not entry:
        return unavailable("missing", "No live forecast has been published yet.")
    if str(entry.get("status", "")).lower() in ("error", "failed", "failure"):
        return unavailable("error", "The forecasting service reported an error.")

    generated = parse_iso_local(entry.get("generated_at"))
    if generated is None:
        return unavailable("invalid", "The forecast timestamp is missing or invalid.")

    now = now_local()
    age_min = (now - generated).total_seconds() / 60
    if age_min < -5 or age_min > MAX_FORECAST_AGE_MIN:
        return unavailable("stale", "The forecast is out of date.")

    try:
        humidity_by_hour = fetch_forecast_humidity()
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
        humidity_by_hour = {}

    points = []
    for h in entry.get("horizons") or []:
        if not isinstance(h, dict):
            continue
        minutes = safe_float(h.get("horizon_min"))
        if minutes is None or int(minutes) not in FORECAST_HORIZONS:
            continue
        target = parse_iso_local(h.get("time")) or generated + timedelta(minutes=minutes)
        if target <= now - timedelta(minutes=5):
            continue
        indoor_t = safe_float(h.get("indoor_temp_c"))
        indoor_rh = safe_float(h.get("indoor_humidity_pct"))
        outdoor_t = safe_float(h.get("outdoor_temp_c"))
        outdoor_rh = safe_float(h.get("outdoor_humidity_pct"))
        if outdoor_rh is None:
            outdoor_rh = humidity_by_hour.get(hour_key(round_to_hour(target)))
        points.append({
            "horizon_min": int(minutes),
            "time": target.isoformat(),
            "indoor": {
                "temperature_c": round2(indoor_t),
                "humidity_pct": round2(indoor_rh),
                "heat_index_c": calculate_heat_index_c(indoor_t, indoor_rh),
            },
            "outdoor": {
                "temperature_c": round2(outdoor_t),
                "humidity_pct": round2(outdoor_rh),
                "heat_index_c": calculate_heat_index_c(outdoor_t, outdoor_rh),
            },
        })

    points.sort(key=lambda p: p["time"])
    if not any(p["indoor"]["temperature_c"] is not None for p in points):
        return unavailable("invalid", "The forecast has no upcoming hours.")

    return {
        "available": True,
        "status": "ready",
        "generated_at": generated.isoformat(),
        "age_minutes": round(age_min, 1),
        "points": points,
    }


def _minute_of_day(dt: datetime) -> float:
    return dt.hour * 60 + dt.minute + dt.second / 60.0


def _minute_label(minute: float) -> str:
    total = int(round(minute))
    return f"{(total // 60) % 24:02d}:{total % 60:02d}"


def _mean_or_none(values: list) -> Optional[float]:
    return statistics.mean(values) if values else None


def find_crossings(
    samples: list,
    max_gap_min: float,
    deadband: float = CROSSING_DEADBAND,
    min_gap_min: float = MIN_CROSSING_GAP_MIN,
) -> list:
    found: list = []
    prev = None
    for minute, indoor_v, outdoor_v in samples:
        if indoor_v is None or outdoor_v is None:
            prev = None
            continue
        delta = indoor_v - outdoor_v
        if abs(delta) < deadband:
            continue
        if prev is not None:
            p_min, p_in, p_delta = prev
            if (minute - p_min) <= max_gap_min and (p_delta > 0) != (delta > 0):
                frac = (0.0 - p_delta) / (delta - p_delta)
                c_min = p_min + frac * (minute - p_min)
                direction = "outdoor_cooler" if delta > 0 else "outdoor_warmer"
                if found and (c_min - found[-1]["minute"]) < min_gap_min and found[-1]["direction"] != direction:
                    found.pop()
                else:
                    found.append({
                        "minute": round(c_min, 2),
                        "label": _minute_label(c_min),
                        "value": round(p_in + frac * (indoor_v - p_in), 2),
                        "direction": direction,
                    })
        prev = (minute, indoor_v, delta)
    return found


def _point(temp: Optional[float], hi: Optional[float]) -> Optional[Dict[str, Any]]:
    if temp is None:
        return None
    return {"temp": round(temp, 2), "hi": round2(hi)}


def build_crossover_day_payload(day: Optional[str] = None, view: str = "raw", horizon: int = 60) -> Dict[str, Any]:
    try:
        available = list_forecast_dates()
    except requests.RequestException:
        available = []

    day = valid_date(day) or (available[-1] if available else now_local().strftime("%Y-%m-%d"))
    view = "hourly" if view == "hourly" else "raw"
    horizon = horizon if horizon in FORECAST_HORIZONS else 60
    base = datetime.strptime(day, "%Y-%m-%d")

    predictions: Dict[datetime, Dict[str, Optional[float]]] = {}
    try:
        bucket = firebase_get(f"/forecast_logs/{day}.json")
    except requests.RequestException:
        bucket = None
    if isinstance(bucket, dict):
        for time_key in sorted(bucket.keys()):
            entry = bucket[time_key]
            if not isinstance(entry, dict):
                continue
            generated = parse_iso_local(entry.get("generated_at"))
            for h in entry.get("horizons") or []:
                if not isinstance(h, dict):
                    continue
                minutes = safe_float(h.get("horizon_min"))
                if minutes is None or int(minutes) != horizon:
                    continue
                target = parse_iso_local(h.get("time"))
                if target is None and generated is not None:
                    target = generated + timedelta(minutes=minutes)
                if target is None or target.strftime("%Y-%m-%d") != day:
                    continue
                in_t = safe_float(h.get("indoor_temp_c"))
                out_t = safe_float(h.get("outdoor_temp_c"))
                if in_t is None and out_t is None:
                    continue
                predictions[target] = {
                    "in_t": in_t,
                    "in_rh": safe_float(h.get("indoor_humidity_pct")),
                    "out_t": out_t,
                }

    sensor: List[tuple] = []
    try:
        sensor_bucket = firebase_get(f"/outdoor_logs/{day}.json")
    except requests.RequestException:
        sensor_bucket = None
    if isinstance(sensor_bucket, dict):
        for time_key, record in sensor_bucket.items():
            if not isinstance(record, dict):
                continue
            s_dt = None
            for fmt in ("%H:%M:%S", "%H:%M"):
                try:
                    s_dt = datetime.strptime(f"{day} {time_key}", f"%Y-%m-%d {fmt}")
                    break
                except ValueError:
                    continue
            if s_dt is None:
                continue
            s_t, s_rh, s_hi = read_sensor_record(record)
            if s_t is None and s_rh is None:
                continue
            sensor.append((s_dt, s_t, s_rh, s_hi))
        sensor.sort(key=lambda x: x[0])
    sensor_secs = [(x[0] - base).total_seconds() for x in sensor]

    def nearest_sensor(dt: datetime) -> Optional[tuple]:
        if not sensor:
            return None
        target = (dt - base).total_seconds()
        i = bisect.bisect_left(sensor_secs, target)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(sensor):
                gap = abs(sensor_secs[j] - target)
                if gap <= SENSOR_PAIR_TOLERANCE_S and (best is None or gap < best[0]):
                    best = (gap, sensor[j])
        return best[1] if best else None

    try:
        archive_rh = {
            k: p["humidity_pct"] for k, p in fetch_archive_day(day).items() if p.get("humidity_pct") is not None
        }
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
        archive_rh = {}

    points: List[Dict[str, Any]] = []
    sensor_raw: List[Dict[str, Any]] = []

    if view == "raw":
        for target in sorted(predictions):
            p = predictions[target]
            near = nearest_sensor(target)
            rh_api = archive_rh.get(hour_key(target))
            if rh_api is None and near is not None:
                rh_api = near[2]
            points.append({
                "minute": round(_minute_of_day(target), 2),
                "label": target.strftime("%H:%M"),
                "indoor": _point(p["in_t"], calculate_heat_index_c(p["in_t"], p["in_rh"])),
                "api": _point(p["out_t"], calculate_heat_index_c(p["out_t"], rh_api)),
                "sensor": _point(near[1], near[3]) if near is not None else None,
            })
        for s_dt, s_t, _s_rh, s_hi in sensor:
            if s_t is not None:
                sensor_raw.append({
                    "minute": round(_minute_of_day(s_dt), 2),
                    "label": s_dt.strftime("%H:%M"),
                    "temp": s_t,
                    "hi": s_hi,
                })
    else:
        by_hour: Dict[int, Dict[str, list]] = {}

        def slot(hour: int) -> Dict[str, list]:
            return by_hour.setdefault(hour, {"in_t": [], "in_rh": [], "out_t": [], "s_t": [], "s_rh": []})

        for target, p in predictions.items():
            bucket_h = slot(target.hour)
            for key, value in (("in_t", p["in_t"]), ("in_rh", p["in_rh"]), ("out_t", p["out_t"])):
                if value is not None:
                    bucket_h[key].append(value)
        for s_dt, s_t, s_rh, _s_hi in sensor:
            bucket_h = slot(s_dt.hour)
            if s_t is not None:
                bucket_h["s_t"].append(s_t)
            if s_rh is not None:
                bucket_h["s_rh"].append(s_rh)

        for hour in sorted(by_hour):
            b = by_hour[hour]
            in_t, in_rh = _mean_or_none(b["in_t"]), _mean_or_none(b["in_rh"])
            out_t = _mean_or_none(b["out_t"])
            s_t, s_rh = _mean_or_none(b["s_t"]), _mean_or_none(b["s_rh"])
            rh_api = archive_rh.get(hour_key(base + timedelta(hours=hour)))
            if rh_api is None:
                rh_api = s_rh
            points.append({
                "minute": hour * 60,
                "label": f"{hour:02d}:00",
                "indoor": _point(in_t, calculate_heat_index_c(in_t, in_rh)),
                "api": _point(out_t, calculate_heat_index_c(out_t, rh_api)),
                "sensor": _point(s_t, calculate_heat_index_c(s_t, s_rh)),
            })

    max_gap = 90.0 if view == "raw" else 130.0
    crossings: Dict[str, Dict[str, list]] = {}
    for metric in ("temp", "hi"):
        crossings[metric] = {}
        for source in ("api", "sensor"):
            samples = [
                (
                    pt["minute"],
                    pt["indoor"][metric] if pt["indoor"] else None,
                    pt[source][metric] if pt[source] else None,
                )
                for pt in points
            ]
            crossings[metric][source] = find_crossings(samples, max_gap)

    diffs = [pt["api"]["temp"] - pt["sensor"]["temp"] for pt in points if pt["api"] and pt["sensor"]]

    return {
        "date": day,
        "view": view,
        "horizon_min": horizon,
        "available_dates": available,
        "points": points,
        "sensor_raw": sensor_raw,
        "crossings": crossings,
        "stats": {
            "indoor_points": sum(1 for pt in points if pt["indoor"]),
            "sensor_points": len(sensor),
            "pairs": len(diffs),
            "mean_bias_c": round(statistics.mean(diffs), 2) if diffs else None,
        },
    }


def call_deepseek_chat(system_instruction: str, user_message: str, history: list) -> str:
    if not DEEPSEEK_API_KEY:
        raise RuntimeError("The chat service is not configured.")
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


@app.api_route("/", methods=["GET", "HEAD"])
async def root():
    return {"service": "Smart Thermal Hostel API", "status": "ok"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/live-data")
def get_live_data():
    try:
        return {"status": "success", "data": fetch_environment_snapshot()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/api/dashboard")
def get_dashboard() -> Dict[str, Any]:
    def node(key: str) -> Any:
        try:
            return firebase_get(FIREBASE_NODES[key])
        except requests.RequestException:
            return None

    indoor_raw = node("indoor_live")
    outdoor_raw = node("outdoor_live")
    comparison = node("live_comparison")
    if indoor_raw is None and outdoor_raw is None:
        raise HTTPException(status_code=502, detail="Live sensor data is unavailable right now.")

    outdoor_raw = outdoor_raw if isinstance(outdoor_raw, dict) else {}
    comparison = comparison if isinstance(comparison, dict) else {}
    env = normalize_environment(indoor_raw, outdoor_raw)

    indoor, outdoor = env["indoor"], env["outdoor"]
    hi_diff = None
    if indoor["heat_index"] is not None and outdoor["heat_index"] is not None:
        hi_diff = round(indoor["heat_index"] - outdoor["heat_index"], 2)
    else:
        hi_diff = safe_float(comparison.get("hi_difference"))

    temp_diff = None
    if indoor["temperature"] is not None and outdoor["temperature"] is not None:
        temp_diff = indoor["temperature"] - outdoor["temperature"]

    relay_raw = comparison.get("relay_state", env["relay_state"])
    relay_on = str(relay_raw).strip().upper() in ("1", "ON", "TRUE")
    if temp_diff is not None and temp_diff > 0:
        default_decision = "Outdoor is cooler than indoor. Ventilation is favorable."
    else:
        default_decision = "Outdoor is warmer than indoor. Keep the room enclosed."

    return {
        "indoor": {
            **indoor,
            "date": env["date"],
            "time": env["time"],
        },
        "outdoor": {
            **outdoor,
            "date": outdoor_raw.get("date", env["date"]),
            "time": outdoor_raw.get("time_MYT", env["time"]),
        },
        "comparison": {
            "hi_difference": hi_diff,
            "control_mode": comparison.get("control_mode") or "AUTO",
            "relay_state": "ON" if relay_on else "OFF",
            "decision": comparison.get("decision") or default_decision,
        },
    }


@app.get("/api/live-forecast")
def get_live_forecast() -> Dict[str, Any]:
    return build_live_forecast_payload()


@app.get("/api/hourly-history")
def get_hourly_history(date: Optional[str] = None) -> Dict[str, Any]:
    if date is not None and valid_date(date) is None:
        raise HTTPException(status_code=400, detail="date must be YYYY-MM-DD")
    try:
        return build_hourly_history_payload(date)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Hourly history error: {exc}")


@app.get("/api/crossover")
def get_crossover(date: Optional[str] = None, view: str = "raw", horizon: int = 60) -> Dict[str, Any]:
    if date is not None and valid_date(date) is None:
        raise HTTPException(status_code=400, detail="date must be YYYY-MM-DD")
    if horizon not in FORECAST_HORIZONS:
        raise HTTPException(status_code=400, detail="horizon must be 60, 120 or 180")
    try:
        return build_crossover_day_payload(date, view, horizon)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Crossover error: {exc}")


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
        return {
            "status": "success",
            "advice": re.sub(r"\*+", "", raw_answer).strip(),
            "language": language,
            "conditions": env,
        }
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"External service error: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
