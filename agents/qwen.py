"""An agent that asks a vision-language model (VLM) what to do.

Every turn:  screenshot + question  ->  Qwen  ->  one word  ->  key press

Setup (once):  uv sync --group vlm
Play:          scripts/play.sh --game off_line --agent agents/qwen.py --minutes 2
Then read:     agent.log in the newest folder inside runs/

It runs on the processor by default, which is slow: about 24 seconds per answer
while the game is running, so it gets about 5 turns in 2 minutes.
With about 9 GB of free GPU memory, put VLM_DEVICE=cuda in front of the play command.
"""
import io
import os
import time

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from gga.protocol import Action

MODEL = os.environ.get("VLM_MODEL", "Qwen/Qwen3.5-4B")
DEVICE = os.environ.get("VLM_DEVICE", "cpu")

# The words the model may answer with, and the key each one presses.
KEYS = {"SPACE": "Space", "LEFT": "ArrowLeft", "RIGHT": "ArrowRight"}   # STAY presses nothing

QUESTION = """You are playing a game.
Goal: {description}
Controls: {controls}
You are the big square at the bottom. Other squares fall from the top.
What do you press now? Answer with one word: SPACE, LEFT, RIGHT or STAY."""


class Agent:
    def __init__(self):
        """Load the model. This happens once, before the game's clock starts."""
        if DEVICE == "cpu":
            torch.set_num_threads(4)          # leave half of the processor to the game
        self.processor = AutoProcessor.from_pretrained(MODEL)
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL, dtype=torch.float32 if DEVICE == "cpu" else torch.bfloat16).to(DEVICE).eval()

    def step(self, obs, tools):
        """One turn: look, ask, act."""
        picture = Image.open(io.BytesIO(obs.image)).convert("RGB")
        question = QUESTION.format(**{k: obs.info[k] for k in ("description", "controls")})

        start = time.time()
        answer = self.ask(picture, question)
        seconds = time.time() - start
        print(f"game time {obs.elapsed_s:5.1f} s | answer {answer!r} after {seconds:.1f} s", flush=True)

        note = {"answer": answer, "seconds": round(seconds, 1)}      # saved in steps.jsonl
        key = KEYS.get(answer.strip(" .").upper())
        if key is None:                                              # STAY, or something unexpected
            return Action("skip", {}, note)
        return Action("press_key", {"key": key, "hold_ms": 150}, note)

    def ask(self, picture, question):
        """Send one picture and one question to the model, and return its text."""
        message = [{"role": "user", "content": [{"type": "image", "image": picture},
                                                {"type": "text", "text": question}]}]
        inputs = self.processor.apply_chat_template(
            message, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", enable_thinking=False).to(DEVICE)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=6, do_sample=False)
        new_tokens = output[:, inputs["input_ids"].shape[1]:]        # drop the question
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
