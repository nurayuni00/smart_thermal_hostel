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


def classify_temperature(temp_c: float) -> str:
    if temp_c < 24.0:
        return "Cold"
    elif temp_c < 28.0:
        return "Comfortable"
    elif temp_c < 34.0:
        return "Warm"
    else:
        return "Hot"


def extract_outdoor_temp(sensor_data: dict, fallback_temp: float) -> float:
    candidate_keys = [
        "suhu_luar",
        "outdoor_temp",
        "outside_temp",
        "outdoor_temperature",
        "external_temp",
        "weather_temp",
    ]
    for key in candidate_keys:
        val = sensor_data.get(key)
        if val is not None and val != "":
            try:
                return float(val)
            except (TypeError, ValueError):
                continue
    return fallback_temp


def fetch_environment_snapshot():
    response_fb = requests.get(FIREBASE_LIVE_URL, timeout=5)
    sensor_data = response_fb.json() if response_fb.status_code == 200 else None

    if not sensor_data or not isinstance(sensor_data, dict):
        iot_temp = 28.77
        outdoor_temp = 31.5
        iot_humidity = 75.3
        iot_heat_index = 36.22
        relay = 0
        tarikh = "2026-12-04"
        masa = "12:37:00"
    else:
        iot_temp = float(sensor_data.get("suhu", 28.77))
        outdoor_temp = extract_outdoor_temp(sensor_data, iot_temp)
        iot_humidity = float(sensor_data.get("kelembapan", 75.3))
        iot_heat_index = float(sensor_data.get("heat_index", iot_temp))
        relay = sensor_data.get("relay_state", 0)
        tarikh = sensor_data.get("tarikh", "-")
        masa = sensor_data.get("masa_MYT", "-")

    indoor_class = classify_temperature(iot_temp)
    outdoor_class = classify_temperature(outdoor_temp)
    smartplug_alert = indoor_class in ["Warm", "Hot"]

    return {
        "temperature": round(iot_temp, 2),
        "indoor_temperature": round(iot_temp, 2),
        "indoor_classification": indoor_class,
        "outdoor_temperature": round(outdoor_temp, 2),
        "outdoor_classification": outdoor_class,
        "humidity": round(iot_humidity, 2),
        "heat_index": round(iot_heat_index, 2),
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

        system_instruction = (
            "You are the AI Study Environment Chatbot for the Smart Thermal Hostel project. "
            "Analyze the live Firebase IoT data below:\n"
            f"- Indoor Temperature = {env['indoor_temperature']}°C (Classification: {env['indoor_classification']})\n"
            f"- Outdoor Temperature = {env['outdoor_temperature']}°C (Classification: {env['outdoor_classification']})\n"
            f"- Humidity = {env['humidity']}%, Heat Index = {env['heat_index']}°C, "
            f"Relay State = {env['relay_state']} (Recorded: {env['tarikh']} {env['masa']} MYT).\n"
            "- Temperature (°C) Classification Scale: Cold (< 24.0°C), Comfortable (24.0°C to < 28.0°C), "
            "Warm (28.0°C to < 34.0°C), Hot (>= 34.0°C).\n"
            f"- Smartplug Telegram Alert Status: {'TRIGGERED' if env['smartplug_alert'] else 'NORMAL'} "
            f"(Telegram Bot: {env['telegram_bot_url']}).\n\n"
            "Instructions:\n"
            "1. Compare indoor and outdoor temperatures and their classifications using the scale above.\n"
            "2. Validate whether any high-heat Telegram alert is accurate or a false positive based on current indoor temperature and classification.\n"
            "3. Give clear, practical advice tailored to the user's question (such as opening windows if outdoor is cooler).\n"
            "4. Write in clean plain text only. NEVER use markdown asterisks (**)."
        )

        bot_reply = call_deepseek_chat(system_instruction, data.user_message)
        clean_reply = bot_reply.replace("**", "")

        return {
            "status": "success",
            "advice": clean_reply,
            "simulated_room_conditions": env,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
