import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

MODEL_ID = "google/gemma-4-E2B-it"

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    dtype="auto",
    device_map="auto",
)

SYSTEM_RULE = (
    "You are an audio-first robot companion. "
    "Treat audio as your primary spoken channel, photos as visual context, "
    "and text as direct instructions. Reply briefly and naturally."
)


def ask_companion(
    text: str,
    audio_path: str | None = None,
    image_path: str | None = None,
) -> str:
    content: list[dict] = []

    if audio_path:
        content.append({"type": "audio", "audio": audio_path})
    if image_path:
        content.append({"type": "image", "image": image_path})
    content.append({"type": "text", "text": text})

    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_RULE}]},
        {"role": "user", "content": content},
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    ).to(model.device)

    input_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=160)

    return processor.decode(outputs[0][input_len:], skip_special_tokens=True).strip()


if __name__ == "__main__":
    print(ask_companion("Hey there, can you hear and see me?"))
    
