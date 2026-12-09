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
    "ta": "Tamil (தமிழ்)",
}
DEFAULT_LANGUAGE = "en"

# Conversation memory sent with each chat request (keeps follow-up questions working).
MAX_HISTORY_MESSAGES = 6
MAX_HISTORY_CHARS = 800
MAX_USER_CHARS = 1000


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
    data_source = "live"

    if not sensor_data or not isinstance(sensor_data, dict):
        data_source = "fallback"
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
        # "fallback" means Firebase returned nothing and default values were used.
        "data_source": data_source,
    }


def call_deepseek_chat(system_instruction: str, user_message: str, history: list[dict] | None = None) -> str:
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
            *(history or []),
            {"role": "user", "content": user_message},
        ],
        # Lower temperature keeps answers factual; max_tokens is generous because Tamil/Chinese use more tokens.
        "temperature": 0.4,
        "max_tokens": 600,
    }
    resp = requests.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=30)
    resp.raise_for_status()
    result = resp.json()
    return result["choices"][0]["message"]["content"]


class HistoryMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    user_message: str
    language: str = DEFAULT_LANGUAGE
    history: list[HistoryMessage] = []


def clean_history(history: list[HistoryMessage]) -> list[dict]:
    """Keep only the last few turns, with safe roles and bounded length."""
    cleaned = []
    for m in history[-MAX_HISTORY_MESSAGES:]:
        content = m.content.strip()[:MAX_HISTORY_CHARS]
        if content:
            role = "assistant" if m.role in ("assistant", "bot") else "user"
            cleaned.append({"role": role, "content": content})
    return cleaned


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

        source_note = (
            "LIVE sensor readings from Firebase."
            if env["data_source"] == "live"
            else "FALLBACK ESTIMATES (live sensor data is unavailable right now)."
        )

        system_instruction = (
            "You are the AI Study Environment Chatbot for the Smart Thermal Hostel project.\n\n"
            f"CURRENT DATA ({source_note}):\n"
            f"- Indoor Room: Temperature = {indoor['temperature']}°C, Humidity = {indoor['humidity']}%, "
            f"Heat Index = {indoor['heat_index']}°C, Classification = {indoor['classification']}.\n"
            f"- Outdoor: Temperature = {outdoor['temperature']}°C, Humidity = {outdoor['humidity']}%, "
            f"Heat Index = {outdoor['heat_index']}°C, Classification = {outdoor['classification']}.\n"
            f"- Relay State = {env['relay_state']} (Recorded: {env['tarikh']} {env['masa']} MYT).\n"
            f"- Smartplug Telegram Alert: {'TRIGGERED' if env['smartplug_alert'] else 'NORMAL'} "
            f"(Telegram Bot: {env['telegram_bot_url']}).\n"
            "- Classification scale (Heat Index °C): Cold (< 24.0), Comfortable (24.0 to < 28.0), "
            "Warm (28.0 to < 34.0), Hot (>= 34.0). Always classify by Heat Index, not by temperature.\n"
            "- An alert is accurate when the Indoor classification is Warm or Hot; otherwise it is a false positive.\n\n"
            "RESPONSE RULES (follow strictly):\n"
            "1. Answer ONLY what the user asked. Put the direct answer in the first sentence.\n"
            "2. Use only the facts needed for that answer, usually 1 to 3 numbers with units. Never recite all the data.\n"
            "3. Keep it short: 2 to 4 sentences, about 70 words at most (about 120 characters for Chinese). "
            "A simple question gets 1 to 2 sentences.\n"
            "4. If practical steps help, give at most 3 steps, each on its own line starting with '- ', each under 15 words.\n"
            "5. No greetings, sign-offs, disclaimers, or repeating the question.\n"
            "6. If the user asks about something unrelated to room comfort, heat, ventilation, studying conditions, "
            "alerts or this dashboard, reply in one sentence that you can only help with those topics.\n"
            "7. Never invent values that are not listed above. If the data is FALLBACK ESTIMATES, say in one short "
            "sentence that live sensor data is unavailable and the figures are estimates.\n"
            "8. Plain text only. NEVER use markdown (no asterisks, no # headings).\n"
            f"9. Write your entire reply in {lang_name}, even if the user writes in another language. "
            "Keep numbers and units (°C, %) exactly as given. Classification names may be translated naturally."
        )

        user_message = data.user_message.strip()[:MAX_USER_CHARS]
        bot_reply = call_deepseek_chat(system_instruction, user_message, clean_history(data.history))
        clean_reply = bot_reply.replace("**", "").strip()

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
