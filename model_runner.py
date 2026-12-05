from io import BytesIO
import os
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, Header, HTTPException
import httpx
from PIL import Image
from pydantic import BaseModel
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

MODEL_ID = os.getenv("MODEL_ID", "google/gemma-4-E2B-it")
RUNNER_API_KEY = os.getenv("MODEL_RUNNER_API_KEY", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip() or None

processor = AutoProcessor.from_pretrained(MODEL_ID, token=HF_TOKEN)
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    dtype="auto",
    device_map="auto",
    token=HF_TOKEN,
)
model.eval()

app = FastAPI(title="Gemma 4 E2B Model Runner")


class GenerateRequest(BaseModel):
    messages: list[dict[str, Any]]
    max_new_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 64


async def _download_bytes(url: str) -> bytes:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise HTTPException(status_code=400, detail=f"Unsupported media URL scheme: {url}")
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.content


async def _prepare_messages(raw_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert URLs in image/audio blocks into loaded objects for AutoProcessor."""
    prepared: list[dict[str, Any]] = []
    for msg in raw_messages:
        role = msg.get("role", "user")
        new_content: list[dict[str, Any]] = []
        for part in msg.get("content", []):
            part_type = part.get("type")
            if part_type == "image" and "image" in part:
                img_val = part["image"]
                if isinstance(img_val, str) and img_val.startswith(("http://", "https://")):
                    raw = await _download_bytes(img_val)
                    img_obj = Image.open(BytesIO(raw)).convert("RGB")
                    new_content.append({"type": "image", "image": img_obj})
                else:
                    new_content.append(part)
            elif part_type == "audio" and "audio" in part:
                aud_val = part["audio"]
                if isinstance(aud_val, str) and aud_val.startswith(("http://", "https://")):
                    raw = await _download_bytes(aud_val)
                    new_content.append({"type": "audio", "audio": BytesIO(raw)})
                else:
                    new_content.append(part)
            else:
                new_content.append(part)
        prepared.append({"role": role, "content": new_content})
    return prepared


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_ID}


@app.post("/generate")
async def generate(
    req: GenerateRequest,
    authorization: str | None = Header(default=None),
) -> dict[str, str]:
    if RUNNER_API_KEY:
        expected = f"Bearer {RUNNER_API_KEY}"
        if authorization != expected:
            raise HTTPException(status_code=401, detail="Unauthorized")

    messages = await _prepare_messages(req.messages)

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    ).to(model.device)

    input_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            do_sample=True,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
        )

    reply = processor.decode(outputs[0][input_len:], skip_special_tokens=True).strip()
    return {"reply": reply}
