import json
import os
from flask import Flask, jsonify, request
from google import genai
from google.genai import types

app = Flask(__name__)

# Reads GEMINI_API_KEY from Render Environment Variables
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

SYSTEM_INSTRUCTION = """
You are Echo AI, a helpful robotics assistant.
Return ONLY valid JSON matching this schema:
{"reply": "short spoken or text response", "action": "IDLE", "speed": 0}
Allowed actions: IDLE, MOVE_FWD, MOVE_BACK, TURN_LEFT, TURN_RIGHT, STOP, WAVE.
Keep speed between 0 and 255.
"""


@app.get("/ping")
def ping():
    return "OK", 200


@app.post("/ask")
def ask_echo():
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()
    if not user_message:
        return jsonify({"reply": "No message received.", "action": "IDLE", "speed": 0}), 400

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )

    try:
        parsed = json.loads(response.text)
    except json.JSONDecodeError:
        parsed = {"reply": response.text, "action": "IDLE", "speed": 0}

    return jsonify(parsed), 200
  
