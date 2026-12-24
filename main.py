import bisect
import json
import math
import os
import re
import statistics
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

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

# Simple in-memory caches for Open-Meteo responses
_weather_cache: Dict[str, Tuple[float, Any]] = {}


def now_local() -> datetime:
    return datetime.now(SGT).replace(tzinfo=None)


def to_local_naive(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt
    return dt.astimezone(SGT).replace(tzinfo=None)


def parse_date_param(date_str: Optional[str]) -> str:
    if date_str is None or date_str == "":
        return now_local().strftime("%Y-%m-%d")
    if not DATE_RE.match(date_str):
        raise HTTPException(status_code=400, detail="Invalid date format; expected YYYY-MM-DD.")
    return date_str


def is_valid_date_str(date_str: Any) -> bool:
    return isinstance(date_str, str) and bool(DATE_RE.match(date_str))


def _firebase_url(path: str) -> str:
    url = f"{FIREBASE_BASE_URL}{path}"
    if FIREBASE_AUTH:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}auth={FIREBASE_AUTH}"
    return url


def fetch_firebase(path: str) -> Any:
    try:
        res = requests.get(_firebase_url(path), timeout=REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Firebase request failed: {exc}") from exc
    if res.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Firebase returned HTTP {res.status_code}")
    try:
        return res.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="Invalid JSON from Firebase") from exc


def _num(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None or value == "":
        return default
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(f):
        return default
    return f


def compute_heat_index_c(temp_c: Optional[float], humidity_pct: Optional[float]) -> Optional[float]:
    """Rothfusz regression heat index in °C, or simple temperature fallback."""
    if temp_c is None:
        return None
    if humidity_pct is None:
        return round(temp_c, 1)
    t_f = temp_c * 9.0 / 5.0 + 32.0
    rh = max(0.0, min(100.0, float(humidity_pct)))
    if t_f < 80.0:
        hi_f = 0.5 * (t_f + 61.0 + ((t_f - 68.0) * 1.2) + (rh * 0.094))
    else:
        hi_f = (
            -42.379
            + 2.04901523 * t_f
            + 10.14333127 * rh
            - 0.22475541 * t_f * rh
            - 0.00683783 * t_f * t_f
            - 0.05481717 * rh * rh
            + 0.00122874 * t_f * t_f * rh
            + 0.00085282 * t_f * rh * rh
            - 0.00000199 * t_f * t_f * rh * rh
        )
        if rh < 13.0 and 80.0 <= t_f <= 112.0:
            hi_f -= ((13.0 - rh) / 4.0) * math.sqrt((17.0 - abs(t_f - 95.0)) / 17.0)
        elif rh > 85.0 and 80.0 <= t_f <= 87.0:
            hi_f += ((rh - 85.0) / 10.0) * ((87.0 - t_f) / 5.0)
    hi_c = (hi_f - 32.0) * 5.0 / 9.0
    return round(hi_c, 1)


def classify_heat_index(hi: Optional[float]) -> str:
    if hi is None:
        return "Offline"
    if hi < 24.0:
        return "Cold"
    if hi < 35.0:
        return "Comfortable"
    return "Hot"


def normalize_reading(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    temp = _num(raw.get("temperature_c", raw.get("temperature")))
    hum = _num(raw.get("humidity_pct", raw.get("humidity")))
    hi = _num(raw.get("heat_index_c", raw.get("heat_index")))
    if hi is None:
        hi = compute_heat_index_c(temp, hum)
    classification = raw.get("classification") or classify_heat_index(hi)
    return {
        "temperature": round(temp, 1) if temp is not None else None,
        "humidity": round(hum, 1) if hum is not None else None,
        "heat_index": hi,
        "classification": classification,
        "temperature_c": round(temp, 1) if temp is not None else None,
        "humidity_pct": round(hum, 1) if hum is not None else None,
        "heat_index_c": hi,
        "date": raw.get("date"),
        "time": raw.get("time"),
        "label": raw.get("label"),
    }


def load_live_snapshot() -> Dict[str, Any]:
    indoor_raw = fetch_firebase(FIREBASE_NODES["indoor_live"])
    outdoor_raw = fetch_firebase(FIREBASE_NODES["outdoor_live"])
    try:
        comparison_raw = fetch_firebase(FIREBASE_NODES["live_comparison"])
    except HTTPException:
        comparison_raw = {}

    indoor = normalize_reading(indoor_raw) or {}
    outdoor = normalize_reading(outdoor_raw) or {}

    comparison = comparison_raw if isinstance(comparison_raw, dict) else {}
    if "hi_difference" not in comparison:
        in_hi = indoor.get("heat_index")
        out_hi = outdoor.get("heat_index")
        if in_hi is not None and out_hi is not None:
            comparison["hi_difference"] = round(in_hi - out_hi, 1)
        else:
            comparison["hi_difference"] = None
    comparison.setdefault("control_mode", None)
    comparison.setdefault("relay_state", None)
    comparison.setdefault("decision", None)

    return {"indoor": indoor, "outdoor": outdoor, "comparison": comparison}


def fetch_firebase_dict_by_date(node_path: str) -> Dict[str, Any]:
    raw = fetch_firebase(node_path)
    if isinstance(raw, dict):
        return raw
    return {}


def extract_rows_for_date(logs: Dict[str, Any], date_str: str) -> List[Dict[str, Any]]:
    """
    Supports either:
      - { "2025-01-01": [ {...}, {...} ] }
      - { "2025-01-01": { "HH:MM": {...}, ... } }
      - [ { "date": "2025-01-01", "time": "..." }, ... ]
    """
    if not logs:
        return []

    rows: List[Dict[str, Any]] = []
    if isinstance(logs, dict):
        day_val = logs.get(date_str)
        if isinstance(day_val, list):
            for item in day_val:
                if isinstance(item, dict):
                    rows.append(item)
        elif isinstance(day_val, dict):
            for key, item in day_val.items():
                if isinstance(item, dict):
                    copy = dict(item)
                    copy.setdefault("time", key)
                    rows.append(copy)
        else:
            for day_key, day_val2 in logs.items():
                if not is_valid_date_str(day_key):
                    continue
                if isinstance(day_val2, list):
                    for item in day_val2:
                        if isinstance(item, dict) and item.get("date") == date_str:
                            rows.append(item)
                elif isinstance(day_val2, dict):
                    for key, item in day_val2.items():
                        if isinstance(item, dict) and item.get("date") == date_str:
                            copy = dict(item)
                            copy.setdefault("time", key)
                            rows.append(copy)
    elif isinstance(logs, list):
        for item in logs:
            if isinstance(item, dict) and item.get("date") == date_str:
                rows.append(item)

    return rows


def time_str_to_minute(time_str: Any) -> Optional[float]:
    if time_str is None:
        return None
    s = str(time_str).strip()
    m = re.match(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?", s)
    if not m:
        return None
    hh = int(m.group(1))
    mm = int(m.group(2))
    ss = int(m.group(3)) if m.group(3) else 0
    return hh * 60 + mm + ss / 60.0


def minute_to_hhmm(minute: float) -> str:
    total = int(round(minute))
    return f"{(total // 60) % 24:02d}:{total % 60:02d}"


def get_open_meteo_forecast(date_str: str) -> Dict[str, Any]:
    cache_key = f"forecast:{WEATHER_LATITUDE}:{WEATHER_LONGITUDE}:{date_str}"
    cached = _weather_cache.get(cache_key)
    if cached and (time.time() - cached[0]) < FORECAST_CACHE_SECONDS:
        return cached[1]

    params = {
        "latitude": WEATHER_LATITUDE,
        "longitude": WEATHER_LONGITUDE,
        "hourly": "temperature_2m,relative_humidity_2m",
        "timezone": WEATHER_TIMEZONE,
        "start_date": date_str,
        "end_date": date_str,
    }
    try:
        res = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=REQUEST_TIMEOUT)
        data = res.json() if res.status_code == 200 else {}
    except requests.RequestException:
        data = {}
    _weather_cache[cache_key] = (time.time(), data)
    return data


def get_open_meteo_archive(date_str: str) -> Dict[str, Any]:
    cache_key = f"archive:{WEATHER_LATITUDE}:{WEATHER_LONGITUDE}:{date_str}"
    cached = _weather_cache.get(cache_key)
    if cached and (time.time() - cached[0]) < ARCHIVE_CACHE_SECONDS:
        return cached[1]

    params = {
        "latitude": WEATHER_LATITUDE,
        "longitude": WEATHER_LONGITUDE,
        "hourly": "temperature_2m,relative_humidity_2m",
        "timezone": WEATHER_TIMEZONE,
        "start_date": date_str,
        "end_date": date_str,
    }
    try:
        res = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=REQUEST_TIMEOUT)
        data = res.json() if res.status_code == 200 else {}
    except requests.RequestException:
        data = {}
    _weather_cache[cache_key] = (time.time(), data)
    return data


def weather_hourly_points(meteo: Dict[str, Any]) -> List[Dict[str, Any]]:
    hourly = (meteo or {}).get("hourly") or {}
    times = hourly.get("time") or []
    temps = hourly.get("temperature_2m") or []
    hums = hourly.get("relative_humidity_2m") or []
    out = []
    for idx, tm in enumerate(times):
        temp = _num(temps[idx]) if idx < len(temps) else None
        hum = _num(hums[idx]) if idx < len(hums) else None
        hi = compute_heat_index_c(temp, hum)
        label = str(tm)[11:16] if len(str(tm)) >= 16 else str(tm)
        minute = time_str_to_minute(label)
        out.append({
            "time": tm,
            "label": label,
            "minute": minute,
            "temperature_c": round(temp, 1) if temp is not None else None,
            "humidity_pct": round(hum, 1) if hum is not None else None,
            "heat_index_c": hi,
            "temperature": round(temp, 1) if temp is not None else None,
            "humidity": round(hum, 1) if hum is not None else None,
            "heat_index": hi,
        })
    return out


def safe_round(value: Optional[float], digits: int = 1) -> Optional[float]:
    if value is None:
        return None
    return round(value, digits)


# -----------------------------
# Pydantic models
# -----------------------------

class ChatHistoryItem(BaseModel):
    role: str = Field(..., description="'user' or 'assistant'")
    content: str = Field(..., description="Message content")


class ChatRequest(BaseModel):
    user_message: str = Field(..., description="User question")
    language: Optional[str] = Field(DEFAULT_LANGUAGE, description="Language code")
    history: List[ChatHistoryItem] = Field(default_factory=list, description="Recent chat history")


class ChatResponse(BaseModel):
    advice: str
    conditions: Optional[Dict[str, Any]] = None


# -----------------------------
# Endpoints
# -----------------------------

@app.get("/")
def root() -> Dict[str, Any]:
    return {"service": "Smart Thermal Hostel API", "version": "5.0.0", "status": "ok"}


@app.get("/live-data")
def live_data() -> Dict[str, Any]:
    snapshot = load_live_snapshot()
    return {"data": {"indoor": snapshot["indoor"], "outdoor": snapshot["outdoor"]}}


@app.get("/api/dashboard")
def api_dashboard() -> Dict[str, Any]:
    snapshot = load_live_snapshot()
    return snapshot


@app.get("/api/live-forecast")
def api_live_forecast() -> Dict[str, Any]:
    try:
        raw = fetch_firebase(FIREBASE_NODES["forecast_live"])
    except HTTPException:
        return {"available": False, "points": []}

    points: List[Dict[str, Any]] = []
    if isinstance(raw, dict):
        items = raw.get("points") if isinstance(raw.get("points"), list) else raw
    elif isinstance(raw, list):
        items = raw
    else:
        items = []

    if isinstance(items, dict):
        iterable = []
        for k, v in items.items():
            if isinstance(v, dict):
                copy = dict(v)
                copy.setdefault("time", k)
                iterable.append(copy)
    elif isinstance(items, list):
        iterable = [i for i in items if isinstance(i, dict)]
    else:
        iterable = []

    for item in iterable:
        indoor = normalize_reading(item.get("indoor"))
        outdoor = normalize_reading(item.get("outdoor"))
        tm = item.get("time") or item.get("timestamp") or item.get("label")
        points.append({
            "time": tm,
            "indoor": indoor,
            "outdoor": outdoor,
        })

    return {"available": bool(points), "points": points}


@app.get("/api/hourly-history")
def api_hourly_history(date: Optional[str] = None) -> Dict[str, Any]:
    date_str = parse_date_param(date)
    try:
        forecast_logs = fetch_firebase_dict_by_date(FIREBASE_NODES["forecast_logs"])
    except HTTPException:
        forecast_logs = {}
    try:
        outdoor_logs = fetch_firebase_dict_by_date(FIREBASE_NODES["outdoor_logs"])
    except HTTPException:
        outdoor_logs = {}

    available_dates = sorted(
        {d for d in list(forecast_logs.keys()) if is_valid_date_str(d)}
        | {d for d in list(outdoor_logs.keys()) if is_valid_date_str(d)}
        | {date_str},
        reverse=True,
    )

    indoor_rows = extract_rows_for_date(forecast_logs, date_str)
    outdoor_rows = extract_rows_for_date(outdoor_logs, date_str)

    outdoor_by_minute: Dict[int, Dict[str, Any]] = {}
    for row in outdoor_rows:
        minute = time_str_to_minute(row.get("time") or row.get("label"))
        if minute is not None:
            outdoor_by_minute[int(round(minute))] = normalize_reading(row) or {}

    hourly: List[Dict[str, Any]] = []
    for row in indoor_rows:
        label = row.get("label") or str(row.get("time") or "")[:5]
        minute = time_str_to_minute(label)
        indoor_norm = normalize_reading(row)
        outdoor_match = None
        if minute is not None:
            nearest_key = min(outdoor_by_minute.keys(), key=lambda k: abs(k - minute)) if outdoor_by_minute else None
            if nearest_key is not None and abs(nearest_key - minute) <= SENSOR_PAIR_TOLERANCE_S / 60.0:
                outdoor_match = outdoor_by_minute[nearest_key]
        hourly.append({
            "label": label,
            "indoor": indoor_norm,
            "outdoor": outdoor_match,
        })

    hourly.sort(key=lambda r: time_str_to_minute(r.get("label")) or 0.0)

    if indoor_rows and outdoor_rows:
        outdoor_status = "ok"
    elif indoor_rows and not outdoor_rows:
        outdoor_status = "pending"
    else:
        outdoor_status = "ok" if not indoor_rows else "error"

    return {
        "date": date_str,
        "available_dates": available_dates,
        "has_indoor": bool(indoor_rows),
        "outdoor_status": outdoor_status,
        "hourly": hourly,
    }


def _find_crossings(
    series_indoor: List[Tuple[float, Optional[float]]],
    series_other: List[Tuple[float, Optional[float]]],
    metric_name: str,
) -> List[Dict[str, Any]]:
    """Detect crossover points between indoor and other series with deadband & gap filtering."""
    if not series_indoor or not series_other:
        return []

    other_times = [x for x, _ in series_other]
    paired: List[Tuple[float, float]] = []
    for t, iv in series_indoor:
        if iv is None:
            continue
        idx = bisect.bisect_left(other_times, t)
        candidates = []
        if idx < len(series_other):
            candidates.append(series_other[idx])
        if idx > 0:
            candidates.append(series_other[idx - 1])
        if not candidates:
            continue
        nearest_t, ov = min(candidates, key=lambda c: abs(c[0] - t))
        if ov is None:
            continue
        paired.append((t, iv - ov))

    if len(paired) < 2:
        return []

    crossings: List[Dict[str, Any]] = []
    prev_t, prev_delta = paired[0]
    for t, delta in paired[1:]:
        prev_sign = 0 if abs(prev_delta) < CROSSING_DEADBAND else (1 if prev_delta > 0 else -1)
        curr_sign = 0 if abs(delta) < CROSSING_DEADBAND else (1 if delta > 0 else -1)
        if prev_sign != 0 and curr_sign != 0 and prev_sign != curr_sign:
            cross_minute = prev_t + (t - prev_t) * (abs(prev_delta) / (abs(prev_delta) + abs(delta) + 1e-9))
            if not crossings or (cross_minute - crossings[-1]["minute"]) >= MIN_CROSSING_GAP_MIN:
                direction = "outdoor_cooler" if curr_sign > 0 else "outdoor_warmer"
                crossings.append({
                    "minute": round(cross_minute, 1),
                    "label": minute_to_hhmm(cross_minute),
                    "value": round((iv if False else 0.0), 1),  # placeholder overwritten below
                    "direction": direction,
                })
        prev_t, prev_delta = t, delta

    # Fill actual value at crossover time from indoor series
    if crossings:
        indoor_times = [x for x, _ in series_indoor]
        for c in crossings:
            idx = bisect.bisect_left(indoor_times, c["minute"])
            candidates = []
            if idx < len(series_indoor):
                candidates.append(series_indoor[idx])
            if idx > 0:
                candidates.append(series_indoor[idx - 1])
            if candidates:
                nearest = min(candidates, key=lambda x: abs(x[0] - c["minute"]))
                if nearest[1] is not None:
                    c["value"] = round(nearest[1], 1)

    return crossings


@app.get("/api/crossover")
def api_crossover(
    view: str = "raw",
    horizon: int = 60,
    date: Optional[str] = None,
) -> Dict[str, Any]:
    date_str = parse_date_param(date)
    if horizon not in FORECAST_HORIZONS:
        horizon = 60
    if view not in ("raw", "hourly"):
        view = "raw"

    try:
        forecast_logs = fetch_firebase_dict_by_date(FIREBASE_NODES["forecast_logs"])
    except HTTPException:
        forecast_logs = {}
    try:
        outdoor_logs = fetch_firebase_dict_by_date(FIREBASE_NODES["outdoor_logs"])
    except HTTPException:
        outdoor_logs = {}

    available_dates = sorted(
        {d for d in list(forecast_logs.keys()) if is_valid_date_str(d)}
        | {d for d in list(outdoor_logs.keys()) if is_valid_date_str(d)}
        | {date_str},
        reverse=True,
    )

    indoor_rows = extract_rows_for_date(forecast_logs, date_str)
    outdoor_rows = extract_rows_for_date(outdoor_logs, date_str)

    meteo = get_open_meteo_archive(date_str)
    if not meteo or not meteo.get("hourly"):
        meteo = get_open_meteo_forecast(date_str)
    api_points = weather_hourly_points(meteo)

    # Build point structure keyed by minute
    points_by_minute: Dict[int, Dict[str, Any]] = {}

    def ensure_point(minute: int) -> Dict[str, Any]:
        return points_by_minute.setdefault(
            minute,
            {
                "minute": minute,
                "label": minute_to_hhmm(minute),
                "indoor": {"temperature": None, "humidity": None, "heat_index": None, "t": None, "h": None, "hi": None},
                "api": {"temperature": None, "humidity": None, "heat_index": None, "t": None, "h": None, "hi": None},
                "sensor": {"temperature": None, "humidity": None, "heat_index": None, "t": None, "h": None, "hi": None},
            },
        )

    def to_slot(norm: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not norm:
            return {"temperature": None, "humidity": None, "heat_index": None, "t": None, "h": None, "hi": None}
        t = norm.get("temperature")
        h = norm.get("humidity")
        hi = norm.get("heat_index")
        return {"temperature": t, "humidity": h, "heat_index": hi, "t": t, "h": h, "hi": hi}

    for row in indoor_rows:
        minute = time_str_to_minute(row.get("time") or row.get("label"))
        if minute is None:
            continue
        key = int(round(minute))
        ensure_point(key)["indoor"] = to_slot(normalize_reading(row))

    for row in outdoor_rows:
        minute = time_str_to_minute(row.get("time") or row.get("label"))
        if minute is None:
            continue
        key = int(round(minute))
        ensure_point(key)["sensor"] = to_slot(normalize_reading(row))

    for p in api_points:
        if p.get("minute") is None:
            continue
        key = int(round(p["minute"]))
        ensure_point(key)["api"] = to_slot(p)

    points = [points_by_minute[k] for k in sorted(points_by_minute.keys())]

    sensor_raw = []
    for row in outdoor_rows:
        minute = time_str_to_minute(row.get("time") or row.get("label"))
        if minute is None:
            continue
        norm = normalize_reading(row)
        if not norm:
            continue
        sensor_raw.append({
            "minute": round(minute, 1),
            "temperature": norm.get("temperature"),
            "humidity": norm.get("humidity"),
            "heat_index": norm.get("heat_index"),
            "t": norm.get("temperature"),
            "h": norm.get("humidity"),
            "hi": norm.get("heat_index"),
        })

    # Crossings for temp and hi
    def series_for(points_list: List[Dict[str, Any]], source: str, metric_key: str) -> List[Tuple[float, Optional[float]]]:
        return [(p["minute"], p[source].get(metric_key)) for p in points_list]

    crossings: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"temp": {"api": [], "sensor": []}, "hi": {"api": [], "sensor": []}}
    for metric in ("temp", "hi"):
        indoor_series = series_for(points, "indoor", metric)
        api_series = series_for(points, "api", metric)
        sensor_series = series_for(points, "sensor", metric)
        crossings[metric]["api"] = _find_crossings(indoor_series, api_series, metric)
        crossings[metric]["sensor"] = _find_crossings(indoor_series, sensor_series, metric)

    # Stats: mean bias (forecast vs sensor) on temperature
    diffs = []
    for p in points:
        f = p["api"].get("t")
        s = p["sensor"].get("t")
        if f is not None and s is not None:
            diffs.append(f - s)
    mean_bias = round(statistics.mean(diffs), 2) if diffs else None

    return {
        "date": date_str,
        "available_dates": available_dates,
        "horizon_min": horizon,
        "view": view,
        "points": points,
        "sensor_raw": sensor_raw,
        "crossings": crossings,
        "stats": {
            "mean_bias_c": mean_bias,
        },
    }


def _build_system_prompt(language: str, snapshot: Dict[str, Any]) -> str:
    lang_name = LANGUAGE_NAMES.get(language, LANGUAGE_NAMES[DEFAULT_LANGUAGE])
    ind = snapshot.get("indoor", {})
    out = snapshot.get("outdoor", {})
    cmp = snapshot.get("comparison", {})
    return (
        f"You are the Smart Thermal Hostel Advisor. Answer in {lang_name}.\n"
        f"Live indoor reading: temperature={ind.get('temperature')}°C, humidity={ind.get('humidity')}%, "
        f"heat index={ind.get('heat_index')}°C, classification={ind.get('classification')}.\n"
        f"Live outdoor reading: temperature={out.get('temperature')}°C, humidity={out.get('humidity')}%, "
        f"heat index={out.get('heat_index')}°C, classification={out.get('classification')}.\n"
        f"Comparison: indoor-outdoor heat index difference={cmp.get('hi_difference')}°C, "
        f"control_mode={cmp.get('control_mode')}, relay_state={cmp.get('relay_state')}, decision={cmp.get('decision')}.\n"
        "Give practical, concise advice for hostel study/rest comfort. Reference the live readings."
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    message = (req.user_message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="user_message cannot be empty.")
    if len(message) > MAX_USER_CHARS:
        message = message[:MAX_USER_CHARS]

    language = (req.language or DEFAULT_LANGUAGE).lower()
    if language not in LANGUAGE_NAMES:
        language = DEFAULT_LANGUAGE

    history_items = req.history[-MAX_HISTORY_MESSAGES:]
    messages: List[Dict[str, str]] = []
    for item in history_items:
        role = item.role if item.role in ("user", "assistant") else "user"
        messages.append({"role": role, "content": str(item.content)[:MAX_HISTORY_CHARS]})

    snapshot = load_live_snapshot()
    system_prompt = _build_system_prompt(language, snapshot)

    if not DEEPSEEK_API_KEY:
        raise HTTPException(status_code=500, detail="DEEPSEEK_API_KEY is not configured.")

    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": [{"role": "system", "content": system_prompt}] + messages + [{"role": "user", "content": message}],
        "temperature": 0.4,
    }
    try:
        res = requests.post(
            DEEPSEEK_API_URL,
            headers={
                "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=60,
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"DeepSeek request failed: {exc}") from exc

    if res.status_code != 200:
        detail = "DeepSeek API error."
        try:
            err = res.json()
            detail = err.get("error", {}).get("message") or detail
        except Exception:
            pass
        raise HTTPException(status_code=502, detail=detail)

    data = res.json()
    advice = ""
    try:
        advice = data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError):
        advice = ""

    if not advice:
        advice = "I could not generate a response. Please try again."

    return ChatResponse(advice=advice, conditions=snapshot)
    # -----------------------------
    # Optional legacy/alias routes
    # -----------------------------

    @app.get("/api/live-data")
    def api_live_data_alias() -> Dict[str, Any]:
        return live_data()


    @app.get("/api/health")
    def api_health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "timestamp": now_local().isoformat(),
            "firebase_configured": bool(FIREBASE_BASE_URL),
            "deepseek_configured": bool(DEEPSEEK_API_KEY),
            }


    if __name__ == "__main__":
        import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
