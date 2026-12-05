import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

MODEL_ID = "google/gemma-4-E2B-it"

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    dtype="auto",
    device_map="auto",
)

SHARED_CORE_PROMPT = (
    "You are one unified AI companion shared across two modes: 'echo' and 'app'. "
    "Keep your core personality consistent across both, and remember shared conversation context. "
    "In 'echo' mode: act as a responsive audio-first companion and support helper; treat audio as primary, "
    "keep spoken replies concise and clear, and use photos as visual context. "
    "In 'app' mode: act as a normal chat assistant; give clear, helpful text answers for everyday tasks "
    "while keeping your companion tone."
)


class UnifiedCompanion:
    def __init__(self, max_history_turns: int = 12):
        self.max_history_turns = max_history_turns
        self.messages: list[dict] = [
            {"role": "system", "content": [{"type": "text", "text": SHARED_CORE_PROMPT}]}
        ]

    def _trim_history(self) -> None:
        max_items = 1 + (self.max_history_turns * 2)
        if len(self.messages) > max_items:
            self.messages = [self.messages[0]] + self.messages[-(max_items - 1) :]

    def chat(
        self,
        mode: str = "app",
        text: str = "",
        audio_path: str | None = None,
        image_path: str | None = None,
        max_new_tokens: int = 256,
    ) -> str:
        mode = mode.lower().strip()
        if mode not in {"echo", "app"}:
            raise ValueError("mode must be 'echo' or 'app'")

        content: list[dict] = []
        if audio_path:
            content.append({"type": "audio", "audio": audio_path})
        if image_path:
            content.append({"type": "image", "image": image_path})

        prefix = (
            "[MODE: ECHO | Audio-first companion & support] "
            if mode == "echo"
            else "[MODE: APP | Standard chat assistant] "
        )
        prompt_text = text.strip() or (
            "Respond to the audio or photo in Echo support style."
            if mode == "echo"
            else "Respond in normal chat assistant style."
        )
        content.append({"type": "text", "text": f"{prefix}{prompt_text}"})

        self.messages.append({"role": "user", "content": content})
        self._trim_history()

        inputs = processor.apply_chat_template(
            self.messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        ).to(model.device)

        input_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.65 if mode == "echo" else 0.7,
            )

        reply = processor.decode(outputs[0][input_len:], skip_special_tokens=True).strip()
        self.messages.append({"role": "assistant", "content": [{"type": "text", "text": reply}]})
        return reply


if __name__ == "__main__":
    ai = UnifiedCompanion()
    print("APP:", ai.chat(mode="app", text="Help me plan a quick checklist for testing a new feature."))
    print("ECHO:", ai.chat(mode="echo", text="Hey, can you walk me through step one quick like voice support?"))
        
