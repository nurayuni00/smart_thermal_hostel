import os
import math
import statistics
from datetime import datetime, date, timedelta
from typing import Any, Optional

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Smart Thermal Hostel API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

FIREBASE_BASE_URL = os.getenv(
    "FIREBASE_BASE_URL",
    "https://workshop-2-b62ed-default-rtdb.asia-southeast1.firebasedatabase.app"
).rstrip("/")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
TELEGRAM_BOT_URL = "https://t.me/thermalhostel_g13_bot"

FIREBASE_NODES = {
    FIREBASE_NODES = {
    "indoor_live": "/live_status.json",
    "outdoor_live": "/outdoor_live.json",
    "outdoor_logs": "/outdoor_logs.json",
    "forecast_logs": "/forecast_logs.json",
}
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
REQUEST_TIMEOUT = 8


def firebase_get(node: str) -> Any:
    """Read one Firebase RTDB node. A missing node returns None."""
    url = f"{FIREBASE_BASE_URL}{node}"
    response = requests.get(url, timeout=REQUEST_TIMEOUT)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def pick_float(data: dict, keys: list[str], default: Optional[float] = None) -> Optional[float]:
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
    # Boundary convention: <24°C = Cold; 24°C to <35°C = Comfortable; >=35°C = Hot.
    if heat_index_c < 24:
        return "Cold"
    if heat_index_c < 35:
        return "Comfortable"
    return "Hot"


def calculate_heat_index_c(temp_c: Optional[float], humidity_pct: Optional[float]) -> Optional[float]:
    """NOAA/Rothfusz heat-index approximation. Best suited to warm conditions."""
    if temp_c is None or humidity_pct is None:
        return None
    t_f = temp_c * 9 / 5 + 32
    rh = max(0.0, min(100.0, humidity_pct))
    if t_f < 80:
        hi_f = 0.5 * (t_f + 61 + ((t_f - 68) * 1.2) + (rh * 0.094))
        if hi_f >= 80:
            hi_f = _rothfusz(t_f, rh)
    else:
        hi_f = _rothfusz(t_f, rh)
        if rh < 13 and 80 <= t_f <= 112:
            hi_f -= ((13-rh)/4) * math.sqrt(max(0, (17-abs(t_f-95))/17))
        elif rh > 85 and 80 <= t_f <= 87:
            hi_f += ((rh-85)/10) * ((87-t_f)/5)
    return round((hi_f - 32) * 5 / 9, 2)


def _rothfusz(t: float, rh: float) -> float:
    return (
        -42.379 + 2.04901523*t + 10.14333127*rh - 0.22475541*t*rh
        - 0.00683783*t*t - 0.05481717*rh*rh
        + 0.00122874*t*t*rh + 0.00085282*t*rh*rh
        - 0.00000199*t*t*rh*rh
    )


def normalize_environment(data: Optional[dict], outdoor_fallback: Optional[dict] = None) -> dict:
    data = data if isinstance(data, dict) else {}
    outdoor_fallback = outdoor_fallback if isinstance(outdoor_fallback, dict) else {}

    indoor_temp = pick_float(data, ["temperature", "suhu", "indoor_temp", "indoor_temperature", "room_temp"])
    indoor_humidity = pick_float(data, ["humidity", "kelembapan", "indoor_humidity", "room_humidity"])
    outdoor_temp = pick_float(data, ["suhu_luar", "outdoor_temp", "outdoor_temperature", "outside_temp", "weather_temp"])
    outdoor_humidity = pick_float(data, ["kelembapan_luar", "outdoor_humidity", "outside_humidity", "weather_humidity"])

    if outdoor_temp is None:
        outdoor_temp = pick_float(outdoor_fallback, ["outdoor_temp_c", "outdoor_temp", "outdoor_temperature"])
    if outdoor_humidity is None:
        outdoor_humidity = pick_float(outdoor_fallback, ["outdoor_humidity_pct", "outdoor_humidity", "humidity"])

    indoor_hi = pick_float(data, ["heat_index", "indoor_heat_index", "hi_indoor"])
    outdoor_hi = pick_float(data, ["heat_index_luar", "outdoor_heat_index", "hi_outdoor"])
    if indoor_hi is None:
        indoor_hi = calculate_heat_index_c(indoor_temp, indoor_humidity)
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
        "relay_state": data.get("relay_state", 0),
        "tarikh": data.get("date", data.get("tarikh", "-")),
        "masa": data.get("time_MYT", data.get("masa_MYT", data.get("masa", "-"))),
        "smartplug_alert": classify_heat_index(indoor_hi) == "Hot",
        "telegram_bot_url": TELEGRAM_BOT_URL,
        "data_source": "live" if data else "unavailable",
    }


def parse_record_datetime(record: dict, key_path: str = "") -> Optional[datetime]:
    # Cleaned sensor logs store date and time_MYT as separate fields.
    date_value = record.get("date", record.get("tarikh"))
    time_value = record.get("time_MYT", record.get("masa_MYT", record.get("time", record.get("masa"))))
    if isinstance(date_value, str) and isinstance(time_value, str):
        try:
            return datetime.strptime(f"{date_value.strip()} {time_value.strip()}", "%Y-%m-%d %H:%M:%S")
        except ValueError:
            try:
                return datetime.fromisoformat(f"{date_value.strip()}T{time_value.strip()}")
            except ValueError:
                pass
    for key in ("timestamp", "generated_at", "datetime", "time_MYT", "time", "masa_MYT"):
        value = record.get(key)
        if isinstance(value, (int, float)):
            try:
                return datetime.fromtimestamp(value)
            except (ValueError, OSError):
                pass
        if isinstance(value, str):
            candidate = value.strip().replace("Z", "+00:00")
            for fmt in (None, "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
                try:
                    return datetime.fromisoformat(candidate) if fmt is None else datetime.strptime(candidate, fmt)
                except ValueError:
                    continue
    # RTDB logs are nested by date and then time.
    pieces = [p for p in key_path.split("/") if p]
    if len(pieces) >= 2:
        try:
            return datetime.strptime(f"{pieces[-2]} {pieces[-1]}", "%Y-%m-%d %H:%M:%S")
        except ValueError:
            pass
    return None


def flatten_records(node: Any, path: str = "") -> list[dict]:
    records = []
    if isinstance(node, dict):
        if any(k in node for k in ("temperature", "indoor_temp_c", "indoor_temp", "suhu")):
            row = dict(node)
            row["_path"] = path
            row["_datetime"] = parse_record_datetime(row, path)
            records.append(row)
        else:
            for key, value in node.items():
                records.extend(flatten_records(value, f"{path}/{key}"))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            records.extend(flatten_records(value, f"{path}/{index}"))
    return records


def flatten_forecast_records(node: Any, path: str = "") -> list[dict]:
    """Flatten /forecast_logs, whose leaf records contain a horizons array."""
    records = []
    if isinstance(node, dict):
        if isinstance(node.get("horizons"), list):
            row = dict(node)
            row["_path"] = path
            row["_datetime"] = parse_record_datetime(row, path)
            records.append(row)
        else:
            for key, value in node.items():
                records.extend(flatten_forecast_records(value, f"{path}/{key}"))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            records.extend(flatten_forecast_records(value, f"{path}/{index}"))
    return records


def record_metrics(record: dict, environment: str = "indoor") -> dict:
    if environment == "indoor":
        temp = pick_float(record, ["temperature", "indoor_temp_c", "indoor_temp", "suhu"])
        humidity = pick_float(record, ["humidity", "indoor_humidity_pct", "indoor_humidity", "kelembapan"])
        hi = pick_float(record, ["heat_index", "indoor_heat_index", "heat_index_c"])
    else:
        temp = pick_float(record, ["outdoor_temp_c", "outdoor_temp", "outdoor_temperature", "suhu_luar"])
        humidity = pick_float(record, ["outdoor_humidity_pct", "outdoor_humidity", "outdoor_humidity_pct", "kelembapan_luar"])
        hi = pick_float(record, ["outdoor_heat_index_c", "outdoor_heat_index", "heat_index_luar"])
    if hi is None:
        hi = calculate_heat_index_c(temp, humidity)
    return {"temperature_c": temp, "humidity_pct": humidity, "heat_index_c": hi}


def daily_average_forecast(records: list[dict], environment: str) -> list[dict]:
    """Conservative experimental projection based on daily means in available logs.

    This is a trend baseline, not a trained seven-day weather model. At least
    two distinct days and six usable observations are required. Outdoor fields
    remain null unless outdoor observations actually exist in the history.
    """
    usable = []
    for record in records:
        dt = record.get("_datetime")
        metrics = record_metrics(record, environment)
        if dt and any(v is not None for v in metrics.values()):
            usable.append((dt, metrics))
    if len(usable) < 6 or len({x[0].date() for x in usable}) < 2:
        return []

    grouped: dict[date, dict[str, list[float]]] = {}
    for dt, metrics in usable:
        day = dt.date()
        grouped.setdefault(day, {"temperature_c": [], "humidity_pct": [], "heat_index_c": []})
        for key, value in metrics.items():
            if value is not None:
                grouped[day][key].append(float(value))
    daily = []
    for day in sorted(grouped):
        daily.append({
            "date": day,
            **{key: statistics.mean(values) if values else None for key, values in grouped[day].items()}
        })
    recent = daily[-7:]
    output = []
    metric_keys = ("temperature_c", "humidity_pct")
    for step in range(1, 8):
        item = {"date": (datetime.now().date() + timedelta(days=step)).isoformat()}
        for key in metric_keys:
            vals = [row[key] for row in recent if row[key] is not None]
            if len(vals) >= 2:
                # Damp the observed day-to-day slope to avoid unbounded extrapolation.
                slope = (vals[-1] - vals[0]) / max(1, len(vals)-1)
                projected = statistics.mean(vals[-3:]) + max(-0.15, min(0.15, slope)) * step * 0.25
                if key == "humidity_pct":
                    projected = max(0, min(100, projected))
                item[key] = round(projected, 2)
            else:
                item[key] = None
        item["heat_index_c"] = calculate_heat_index_c(item["temperature_c"], item["humidity_pct"])
        output.append(item)
    return output


def normalize_forecast_live(data: Any) -> dict:
    data = data if isinstance(data, dict) else {}
    horizons = data.get("horizons") or []
    safe_horizons = []
    for item in horizons:
        if not isinstance(item, dict):
            continue
        safe_horizons.append({
            "horizon_min": item.get("horizon_min"),
            "time": item.get("time"),
            "indoor_temp_c": safe_float(item.get("indoor_temp_c")),
            "indoor_humidity_pct": safe_float(item.get("indoor_humidity_pct")),
            "indoor_heat_index_c": calculate_heat_index_c(
                safe_float(item.get("indoor_temp_c")),
                safe_float(item.get("indoor_humidity_pct")),
            ),
            "outdoor_temp_c": safe_float(item.get("outdoor_temp_c")),
            "outdoor_humidity_pct": safe_float(item.get("outdoor_humidity_pct")),
            "outdoor_heat_index_c": calculate_heat_index_c(
                safe_float(item.get("outdoor_temp_c")),
                safe_float(item.get("outdoor_humidity_pct")),
            ),
        })
    return {
        "status": data.get("status", "unavailable"),
        "generated_at": data.get("generated_at"),
        "horizons": safe_horizons,
        "thermal_crossover": data.get("thermal_crossover") or {"found": False},
        "warnings": data.get("warnings") or [],
    }


def build_prediction_payload() -> dict:
    errors = []
    try:
        live_raw = firebase_get(FIREBASE_NODES["live"])
    except requests.RequestException as exc:
        live_raw = None
        errors.append(f"Could not read live_status: {exc}")
    try:
        clean_live = firebase_get(FIREBASE_NODES["cleaned_live"])
    except requests.RequestException as exc:
        clean_live = None
        errors.append(f"Could not read cleaned_sensor_live: {exc}")
    try:
        forecast_live_raw = firebase_get(FIREBASE_NODES["forecast_live"])
    except requests.RequestException as exc:
        forecast_live_raw = None
        errors.append(f"Could not read forecast_live: {exc}")
    try:
        clean_logs = firebase_get(FIREBASE_NODES["cleaned_logs"])
    except requests.RequestException as exc:
        clean_logs = None
        errors.append(f"Could not read cleaned_sensor_logs: {exc}")
    try:
        forecast_logs = firebase_get(FIREBASE_NODES["forecast_logs"])
    except requests.RequestException as exc:
        forecast_logs = None
        errors.append(f"Could not read forecast_logs: {exc}")

    # Merge cleaned indoor fields over raw live_status so the outdoor
    # measurements remain available when cleaned_sensor_live is indoor-only.
    merged_live = {}
    if isinstance(live_raw, dict):
        merged_live.update(live_raw)
    if isinstance(clean_live, dict):
        merged_live.update(clean_live)
    current = normalize_environment(merged_live)
    clean_records = flatten_records(clean_logs)
    if clean_live:
        clean_row = dict(clean_live)
        clean_row["_datetime"] = parse_record_datetime(clean_row)
        clean_records.append(clean_row)

    # Keep only records with a valid timestamp, sort oldest-to-newest.
    clean_records = sorted(
        [r for r in clean_records if r.get("_datetime")],
        key=lambda r: r["_datetime"]
    )
    indoor_7 = daily_average_forecast(clean_records, "indoor")
    outdoor_7 = daily_average_forecast(clean_records, "outdoor")

    # Forecast log snapshots may each contain the official 1h/2h/3h horizons.
    forecast_records = flatten_forecast_records(forecast_logs)
    short_forecast = []
    live_forecast = normalize_forecast_live(forecast_live_raw)
    for horizon in live_forecast["horizons"]:
        short_forecast.append({
            "label": f"+{horizon.get('horizon_min')} min",
            "temperature_c": horizon.get("indoor_temp_c")
        })
    for record in forecast_records[-30:]:
        # Historical forecast log structure is a snapshot, not a sensor record.
        for horizon in record.get("horizons", []) if isinstance(record.get("horizons"), list) else []:
            short_forecast.append({
                "label": str(horizon.get("time") or f"+{horizon.get('horizon_min')} min"),
                "temperature_c": safe_float(horizon.get("indoor_temp_c"))
            })

    actual = []
    outdoor_actual = []
    for record in clean_records[-48:]:
        dt = record.get("_datetime")
        label = dt.strftime("%d %b %H:%M") if dt else "Reading"
        indoor_metrics = record_metrics(record, "indoor")
        if indoor_metrics["temperature_c"] is not None:
            actual.append({"label": label, **indoor_metrics})
        outdoor_metrics = record_metrics(record, "outdoor")
        if any(value is not None for value in outdoor_metrics.values()):
            outdoor_actual.append({"label": label, **outdoor_metrics})

    outdoor_forecast = []
    for horizon in live_forecast["horizons"]:
        outdoor_forecast.append({
            "label": str(horizon.get("time") or f"+{horizon.get('horizon_min')} min"),
            "temperature_c": horizon.get("outdoor_temp_c"),
            "humidity_pct": horizon.get("outdoor_humidity_pct"),
            "heat_index_c": horizon.get("outdoor_heat_index_c"),
        })

    notes = []
    if not indoor_7:
        notes.append("Seven-day indoor projection is unavailable: the cleaned sensor history needs at least six usable readings across two dates.")
    if not outdoor_7:
        notes.append("Seven-day outdoor temperature/humidity/heat-index projection is unavailable because the supplied cleaned sensor log schema contains indoor fields only. Outdoor values will not be invented.")
    if live_forecast["status"] == "ok":
        notes.append("The official model forecast currently provides 60-, 120- and 180-minute horizons only; it is shown separately from the experimental seven-day projection.")
    else:
        notes.append("No valid current short-term forecast snapshot was returned by /forecast_live.json.")
    if errors:
        notes.append("Some Firebase nodes could not be read. " + " ".join(errors))

    return {
        "status": "success" if current["data_source"] == "live" or indoor_7 or live_forecast["status"] == "ok" else "limited",
        "current": current,
        "seven_day": {"indoor": indoor_7, "outdoor": outdoor_7},
        "comparison": {
            "indoor_actual": actual,
            "indoor_forecast": short_forecast,
            "outdoor_actual": outdoor_actual,
            "outdoor_forecast": outdoor_forecast,
            "note": "Cleaned actual readings and official short-term forecast horizons are separate series, not aligned forecast-verification pairs. Outdoor humidity is unavailable in the documented forecast schema unless that field is added by the forecasting pipeline."
        },
        "short_term_forecast": live_forecast,
        "notes": notes,
        "source_nodes": list(FIREBASE_NODES.values()),
    }


def fetch_environment_snapshot() -> dict:
   def fetch_environment_snapshot():

    try:
        indoor_live = firebase_get(
            FIREBASE_NODES["indoor_live"]
        ) or {}
    except Exception:
        indoor_live = {}

    try:
        outdoor_live = firebase_get(
            FIREBASE_NODES["outdoor_live"]
        ) or {}
    except Exception:
        outdoor_live = {}

    indoor_temp = safe_float(
        indoor_live.get("temperature")
    )

    indoor_humidity = safe_float(
        indoor_live.get("humidity")
    )

    indoor_hi = safe_float(
        indoor_live.get("heat_index")
    )

    outdoor_temp = safe_float(
        outdoor_live.get("temperature")
    )

    outdoor_humidity = safe_float(
        outdoor_live.get("humidity")
    )

    outdoor_hi = safe_float(
        outdoor_live.get("heat_index")
    )

    return {
        "temperature": indoor_temp,
        "humidity": indoor_humidity,
        "heat_index": indoor_hi,

        "classification":
            classify_heat_index(indoor_hi),

        "indoor": {
            "temperature": indoor_temp,
            "humidity": indoor_humidity,
            "heat_index": indoor_hi,
            "classification":
                classify_heat_index(indoor_hi)
        },

        "outdoor": {
            "temperature": outdoor_temp,
            "humidity": outdoor_humidity,
            "heat_index": outdoor_hi,
            "classification":
                classify_heat_index(outdoor_hi)
        },

        "tarikh":
            indoor_live.get("date"),

        "masa":
            indoor_live.get("time_MYT"),

        "smartplug_alert":
            classify_heat_index(indoor_hi) == "Hot",

        "telegram_bot_url":
            TELEGRAM_BOT_URL,

        "data_source":
            "firebase"
    }


def call_deepseek_chat(system_instruction: str, user_message: str, history: list[dict]) -> str:
    if not DEEPSEEK_API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY environment variable is not configured.")
    response = requests.post(
        DEEPSEEK_API_URL,
        headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": system_instruction},
                *history,
                {"role": "user", "content": user_message},
            ],
            "temperature": 0.4,
            "max_tokens": 600,
        },
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"].strip()


class HistoryMessage(BaseModel):
    role: str
    content: str = Field(max_length=MAX_HISTORY_CHARS)


class ChatRequest(BaseModel):
    user_message: str = Field(min_length=1, max_length=MAX_USER_CHARS)
    language: str = DEFAULT_LANGUAGE
    history: list[HistoryMessage] = Field(default_factory=list)


def clean_history(history: list[HistoryMessage]) -> list[dict]:
    cleaned = []
    for message in history[-MAX_HISTORY_MESSAGES:]:
        content = message.content.strip()[:MAX_HISTORY_CHARS]
        if content:
            role = "assistant" if message.role in ("assistant", "bot") else "user"
            cleaned.append({"role": role, "content": content})
    return cleaned


@app.get("/")
async def root():
    return {"service": "Smart Thermal Hostel API", "status": "ok", "version": "3.0.0"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/live-data")
async def get_live_data():
    try:
        return {"status": "success", "data": fetch_environment_snapshot()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/prediction-data")
async def get_prediction_data():
    try:
        return build_prediction_payload()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction data processing failed: {exc}")


@app.post("/chat")
async def chat_with_advisor(data: ChatRequest):
    try:
        env = fetch_environment_snapshot()
        indoor, outdoor = env["indoor"], env["outdoor"]
        language = resolve_language(data.language)
        source_note = "live Firebase readings"
        system_instruction = (
            "You are the AI Study Environment Chatbot for Smart Thermal Hostel. "
            f"Use {source_note} only. Indoor: temperature {indoor['temperature']} C, "
            f"humidity {indoor['humidity']}%, heat index {indoor['heat_index']} C, "
            f"classification {indoor['classification']}. Outdoor: temperature {outdoor['temperature']} C, "
            f"humidity {outdoor['humidity']}%, heat index {outdoor['heat_index']} C, "
            f"classification {outdoor['classification']}. "
            "Classify heat index using exactly these categories: Cold <24 C, Comfortable >=24 C and <35 C, Hot >=35 C. "
            "There is no Warm category. Treat exactly 24 C as Comfortable and exactly 35 C as Hot. Never invent unavailable values. "
            "Answer only the question, directly, in 2-4 concise sentences. "
            "If a value is unavailable, say so. Reply entirely in " + LANGUAGE_NAMES[language] + "."
        )
        answer = call_deepseek_chat(
            system_instruction,
            data.user_message.strip()[:MAX_USER_CHARS],
            clean_history(data.history),
        )
        return {
            "status": "success",
            "advice": answer,
            "language": language,
            "simulated_room_conditions": env,
        }
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"External service request failed: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
