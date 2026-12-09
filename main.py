import os
import math
import statistics
from datetime import datetime, date, timedelta
from typing import Any, Optional

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Smart Thermal Hostel API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

FIREBASE_BASE_URL = os.getenv(
    "FIREBASE_BASE_URL",
    "https://workshop-2-b62ed-default-rtdb.asia-southeast1.firebasedatabase.app"
).rstrip("/")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
TELEGRAM_BOT_URL = "https://t.me/thermalhostel_g13_bot"

FIREBASE_NODES = {
    "live": "/live_status.json",
    "forecast_live": "/forecast_live.json",
    "cleaned_live": "/cleaned_sensor_live.json",
    "cleaned_logs": "/cleaned_sensor_logs.json",
    "forecast_logs": "/forecast_logs.json",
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
