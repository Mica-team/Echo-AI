import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx

MODEL_RUNNER_URL = os.getenv("MODEL_RUNNER_URL", "").strip()
MODEL_RUNNER_API_KEY = os.getenv("MODEL_RUNNER_API_KEY", "").strip()
MAX_HISTORY_TURNS = 8

SYSTEM_PROMPT = (
    "You are one unified AI companion across 'echo' (audio-first support and voice companion) "
    "and 'app' (normal chat assistant). Keep one consistent personality and shared context across both modes."
)

app = FastAPI(title="Unified Echo & App Server")

shared_messages: list[dict] = [
    {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}
]


class TurnRequest(BaseModel):
    text: str = ""
    audio_url: str | None = None
    image_url: str | None = None


def trim_history() -> None:
    global shared_messages
    max_items = 1 + (MAX_HISTORY_TURNS * 2)
    if len(shared_messages) > max_items:
        shared_messages = [shared_messages[0]] + shared_messages[-(max_items - 1) :]


async def run_turn(mode: str, req: TurnRequest) -> dict:
    if not MODEL_RUNNER_URL:
        raise HTTPException(status_code=500, detail="MODEL_RUNNER_URL is not configured.")

    content: list[dict] = []
    if req.audio_url:
        content.append({"type": "audio", "audio": req.audio_url})
    if req.image_url:
        content.append({"type": "image", "image": req.image_url})

    mode_tag = (
        "[MODE: ECHO | Audio-first companion & support] "
        if mode == "echo"
        else "[MODE: APP | Normal chat assistant] "
    )
    body_text = req.text.strip() or (
        "Respond briefly and naturally to the audio or photo in Echo support style."
        if mode == "echo"
        else "Respond clearly in normal chat assistant style."
    )
    content.append({"type": "text", "text": f"{mode_tag}{body_text}"})

    shared_messages.append({"role": "user", "content": content})
    trim_history()

    headers = {"Authorization": f"Bearer {MODEL_RUNNER_API_KEY}"} if MODEL_RUNNER_API_KEY else {}

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            MODEL_RUNNER_URL,
            headers=headers,
            json={
                "messages": shared_messages,
                "max_new_tokens": 120 if mode == "echo" else 256,
            },
        )
        resp.raise_for_status()
        reply = resp.json()["reply"].strip()

    shared_messages.append({"role": "assistant", "content": [{"type": "text", "text": reply}]})
    return {"mode": mode, "reply": reply}


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/echo")
async def echo_mode(req: TurnRequest) -> dict:
    return await run_turn("echo", req)


@app.post("/app")
async def app_mode(req: TurnRequest) -> dict:
    return await run_turn("app", req)


@app.post("/reset")
async def reset_session() -> dict:
    global shared_messages
    shared_messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}]
    return {"status": "reset"}
    
