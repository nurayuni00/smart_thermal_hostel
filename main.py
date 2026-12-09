import os
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Smart Thermal Hostel Chatbot API (DeepSeek + Firebase)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
FIREBASE_LIVE_URL = (
    "https://workshop-2-b62ed-default-rtdb.asia-southeast1.firebasedatabase.app/live_status.json"
)
TELEGRAM_BOT_URL = "https://t.me/thermalhostel_g13_bot"

# Languages the dashboard can request for chatbot replies.
LANGUAGE_NAMES = {
    "en": "English",
    "ms": "Bahasa Melayu (Malay)",
    "zh": "Simplified Chinese (简体中文)",
}
DEFAULT_LANGUAGE = "en"


def resolve_language(code: str | None) -> str:
    """Normalise values like 'ms', 'ms-MY', 'zh-CN' to a supported language code."""
    base = (code or DEFAULT_LANGUAGE).strip().lower().split("-")[0]
    return base if base in LANGUAGE_NAMES else DEFAULT_LANGUAGE


def classify_heat_index(heat_index_c: float) -> str:
    if heat_index_c < 24.0:
        return "Cold"
    elif heat_index_c < 28.0:
        return "Comfortable"
    elif heat_index_c < 34.0:
        return "Warm"
    else:
        return "Hot"


def calculate_heat_index_c(temp_c: float, humidity_pct: float) -> float:
    # Standard Rothfusz / NOAA heat index formula converted to Celsius
    t_f = (temp_c * 9.0 / 5.0) + 32.0
    rh = max(0.0, min(100.0, humidity_pct))

    if t_f < 80.0:
        hi_f = 0.5 * (t_f + 61.0 + ((t_f - 68.0) * 1.2) + (rh * 0.094))
        if hi_f >= 80.0:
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
            adjustment = ((13.0 - rh) / 4.0) * (((17.0 - abs(t_f - 95.0)) / 17.0) ** 0.5)
            hi_f -= adjustment
        elif rh > 85.0 and 80.0 <= t_f <= 87.0:
            adjustment = ((rh - 85.0) / 10.0) * ((87.0 - t_f) / 5.0)
            hi_f += adjustment

    return round((hi_f - 32.0) * 5.0 / 9.0, 2)


def pick_float(data: dict, keys: list[str], default: float | None = None) -> float | None:
    for key in keys:
        if key in data and data[key] is not None and data[key] != "":
            try:
                return float(data[key])
            except (TypeError, ValueError):
                continue
    return default


def fetch_environment_snapshot():
    response_fb = requests.get(FIREBASE_LIVE_URL, timeout=5)
    sensor_data = response_fb.json() if response_fb.status_code == 200 else None

    if not sensor_data or not isinstance(sensor_data, dict):
        indoor_temp = 28.77
        indoor_humidity = 75.3
        indoor_hi = 36.22

        outdoor_temp = 31.0
        outdoor_humidity = 70.0
        outdoor_hi = calculate_heat_index_c(outdoor_temp, outdoor_humidity)

        relay = 0
        tarikh = "2026-12-04"
        masa = "12:37:00"
    else:
        indoor_temp = pick_float(sensor_data, ["suhu", "indoor_temp", "indoor_temperature", "room_temp"], 28.77)
        indoor_humidity = pick_float(
            sensor_data, ["kelembapan", "indoor_humidity", "humidity", "room_humidity"], 75.3
        )
        raw_indoor_hi = pick_float(
            sensor_data, ["heat_index", "indoor_heat_index", "hi_indoor"], None
        )
        indoor_hi = (
            round(raw_indoor_hi, 2)
            if raw_indoor_hi is not None
            else calculate_heat_index_c(indoor_temp, indoor_humidity)
        )

        outdoor_temp = pick_float(
            sensor_data,
            ["suhu_luar", "outdoor_temp", "outdoor_temperature", "outside_temp", "weather_temp"],
            indoor_temp,
        )
        outdoor_humidity = pick_float(
            sensor_data,
            ["kelembapan_luar", "outdoor_humidity", "outside_humidity", "weather_humidity"],
            indoor_humidity,
        )
        raw_outdoor_hi = pick_float(
            sensor_data,
            ["heat_index_luar", "outdoor_heat_index", "hi_outdoor", "weather_heat_index"],
            None,
        )
        outdoor_hi = (
            round(raw_outdoor_hi, 2)
            if raw_outdoor_hi is not None
            else calculate_heat_index_c(outdoor_temp, outdoor_humidity)
        )

        relay = sensor_data.get("relay_state", 0)
        tarikh = sensor_data.get("tarikh", "-")
        masa = sensor_data.get("masa_MYT", "-")

    indoor_class = classify_heat_index(indoor_hi)
    outdoor_class = classify_heat_index(outdoor_hi)
    smartplug_alert = indoor_class in ["Warm", "Hot"]

    return {
        "indoor": {
            "temperature": round(indoor_temp, 2),
            "humidity": round(indoor_humidity, 2),
            "heat_index": round(indoor_hi, 2),
            "classification": indoor_class,
        },
        "outdoor": {
            "temperature": round(outdoor_temp, 2),
            "humidity": round(outdoor_humidity, 2),
            "heat_index": round(outdoor_hi, 2),
            "classification": outdoor_class,
        },
        # Backward-compatible top-level keys
        "temperature": round(indoor_temp, 2),
        "humidity": round(indoor_humidity, 2),
        "heat_index": round(indoor_hi, 2),
        "classification": indoor_class,
        "relay_state": relay,
        "tarikh": tarikh,
        "masa": masa,
        "smartplug_alert": smartplug_alert,
        "telegram_bot_url": TELEGRAM_BOT_URL,
    }


def call_deepseek_chat(system_instruction: str, user_message: str) -> str:
    if not DEEPSEEK_API_KEY:
        raise RuntimeError(
            "DEEPSEEK_API_KEY environment variable is not set. Add it in Render Environment Variables or your local environment."
        )

    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_message},
        ],
        "temperature": 0.7,
    }
    resp = requests.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=30)
    resp.raise_for_status()
    result = resp.json()
    return result["choices"][0]["message"]["content"]


class ChatRequest(BaseModel):
    user_message: str
    language: str = DEFAULT_LANGUAGE


@app.get("/live-data")
async def get_live_data():
    try:
        snapshot = fetch_environment_snapshot()
        return {"status": "success", "data": snapshot}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat")
async def chat_with_advisor(data: ChatRequest):
    try:
        env = fetch_environment_snapshot()
        indoor = env["indoor"]
        outdoor = env["outdoor"]
        lang_code = resolve_language(data.language)
        lang_name = LANGUAGE_NAMES[lang_code]

        system_instruction = (
            "You are the AI Study Environment Chatbot for the Smart Thermal Hostel project. "
            "Analyze the live Firebase environment data below:\n"
            f"- Indoor Room: Temperature = {indoor['temperature']}°C, Humidity = {indoor['humidity']}%, "
            f"Heat Index = {indoor['heat_index']}°C, Classification (based on Heat Index) = {indoor['classification']}.\n"
            f"- Outdoor Environment: Temperature = {outdoor['temperature']}°C, Humidity = {outdoor['humidity']}%, "
            f"Heat Index = {outdoor['heat_index']}°C, Classification (based on Heat Index) = {outdoor['classification']}.\n"
            f"- Relay State = {env['relay_state']} (Recorded: {env['tarikh']} {env['masa']} MYT).\n"
            "- Heat Index (°C) Classification Scale: Cold (< 24.0°C), Comfortable (24.0°C to < 28.0°C), "
            "Warm (28.0°C to < 34.0°C), Hot (>= 34.0°C).\n"
            f"- Smartplug Telegram Alert Status: {'TRIGGERED' if env['smartplug_alert'] else 'NORMAL'} "
            f"(Telegram Bot: {env['telegram_bot_url']}).\n\n"
            "Instructions:\n"
            "1. Classify both Indoor Room and Outdoor Environment strictly using their Heat Index (°C) and the scale above.\n"
            "2. Compare Indoor vs. Outdoor conditions and validate whether any high-heat Telegram alert is accurate or a false positive.\n"
            "3. Give clear, practical study and ventilation advice tailored to the user's question.\n"
            "4. Write in clean plain text only. NEVER use markdown asterisks (**).\n"
            f"5. Write your entire reply in {lang_name}, even if the user's message is in another language. "
            "Keep the numeric values and units (°C, %) exactly as given. The classification names "
            "(Cold, Comfortable, Warm, Hot) may be translated naturally into the reply language."
        )

        bot_reply = call_deepseek_chat(system_instruction, data.user_message)
        clean_reply = bot_reply.replace("**", "")

        return {
            "status": "success",
            "advice": clean_reply,
            "language": lang_code,
            "simulated_room_conditions": env,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
