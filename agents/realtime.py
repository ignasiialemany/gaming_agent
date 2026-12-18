"""Our own agent, version 3: an actor that presses keys and a coach that plans, both asked in the background.

This is the baseline's main idea with everything else removed:

  - The game calls step() every 0.2 s. step() must answer at once, so it never waits for the model.
  - A second thread sends the screenshot to the model. When the answer comes back, the next step() plays it.
  - The model answers with one short command, such as "hold ArrowLeft 400".
  - Version 2: each question lists the last five commands played, and says so when the screen has not changed.
  - Version 3: a second, slower question (the coach) is asked every 15 s on its own thread. The coach presses
    nothing: it writes a plan, and every question to the actor shows that plan.

Not here yet (each is a later version): getting past title screens, code that reacts every 0.2 s without the
model, scripts for the sample games.

Try it without a GPU, using the stand-in model that always answers "tap Space":
    uv run python baseline/fake_model.py                                              (terminal 1)
    scripts/play.sh --game off_line --agent agents/realtime.py --minutes 1            (terminal 2)
Then read agent.log in the newest folder inside runs/.
"""
import base64
import json
import os
import threading
import time
import urllib.request

from gga.protocol import Action

MODEL_URL = os.environ.get("MODEL_URL", "http://127.0.0.1:8765")
MODEL_NAME = os.environ.get("MODEL_NAME", "model")

INSTRUCTIONS = """You are playing a video game. You see one screenshot and answer with ONE command, nothing else.
Commands:
  tap KEY          press a key once, e.g. tap Space
  hold KEY MS      hold a key for MS milliseconds, e.g. hold ArrowLeft 400
  click X Y        click a point; X and Y go from 0 (left, top) to 999 (right, bottom)
  wait             do nothing"""

QUESTION = """Goal: {description}
Controls: {controls}
Your last commands:
{history}
Plan: {plan}
{stuck}What do you do now?"""

# The stand-in model recognises the coach by this first sentence.
COACH_INSTRUCTIONS = """You are an expert video-game player and coach. You see one screenshot of a game in progress.
Another player presses the keys; your plan is shown to that player before every move.
Answer with exactly these three lines, each one short:
SCREEN: what is on the screen now
LEARNED: what you have worked out about how this game behaves
PLAN: what the player should do next, in one sentence"""

COACH_QUESTION = """Goal: {description}
Controls: {controls}
The player's last commands:
{history}
Your plan so far: {plan}
{stuck}Write the three lines."""

COACH_EVERY_S = 15.0      # ask the coach this often, in game seconds
COACH_MIN_GAP_S = 6.0     # ... or this soon after the last time, when the screen is stuck
COACH_TOKENS = 300        # room for three short lines


def ask(picture, question, instructions, max_tokens, one_line):
    """Send one screenshot (JPEG bytes) and one question to the model. Return its text."""
    image = "data:image/jpeg;base64," + base64.b64encode(picture).decode()
    body = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}},
                                         {"type": "text", "text": question}]},
        ],
        "max_tokens": max_tokens,      # a low limit keeps the answer fast
        "temperature": 0.0,            # always pick the most likely answer
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if one_line:
        body["stop"] = ["\n"]          # the actor's command is one line; the coach needs three
    request = urllib.request.Request(MODEL_URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=15 if one_line else 60) as reply:
        return json.loads(reply.read())["choices"][0]["message"]["content"].strip()


def to_action(text, info):
    """Turn the model's line into an Action. Anything we can't read becomes skip."""
    words = text.split()
    note = {"model": text}                                           # saved in steps.jsonl
    try:
        command = words[0].lower()
        if command == "tap":
            return Action("press_key", {"key": words[1]}, note)
        if command == "hold":
            ms = min(max(int(words[2]), 50), 2000)                   # keep it between 0.05 s and 2 s
            return Action("press_key", {"key": words[1], "hold_ms": ms}, note)
        if command == "click":
            x = int(words[1]) * info["width"] // 1000                # 0-999 -> pixels
            y = int(words[2]) * info["height"] // 1000
            return Action("click", {"x": x, "y": y}, note)
    except (IndexError, ValueError):
        pass
    return Action("skip", {}, note)


class Agent:
    def __init__(self):
        self.answer = None        # the model's newest answer, waiting to be played
        self.thinking = False     # True while a question is with the model
        self.game_time = 0.0      # the game clock, so the thread can say how old its screenshot is
        self.history_of_actions = []
        self.prev_screenshot = None
        self.plan = ""                # the coach's newest plan, shown to the actor
        self.coach_thinking = False   # True while a question is with the coach
        self.coach_asked_at = None    # game time of the last coach question (None: not asked in this game)
        self.game = 0                 # counts games, so an answer that arrives late for an old game is dropped

    def step(self, obs, tools):
        """Called every 0.2 s. Never waits: plays an answer if one arrived, otherwise skips."""
        if obs.elapsed_s < self.game_time:                           # the clock went back: a new game has started
            self.game += 1
            self.answer, self.plan, self.coach_asked_at = None, "", None
            self.history_of_actions, self.prev_screenshot = [], None
        self.game_time = obs.elapsed_s
        if obs.last_action.get("error"):                             # the game refused our last action
            print(f"refused: {obs.last_action['error']}", flush=True)
        
        #we check if the screenshot is the same as the previous one or initialize the action/and prev_screenshot as first image
        stuck = self.prev_screenshot is not None and self.prev_screenshot == obs.image
        if stuck:
            prefix_question = "The screen has not changed since your last command. Try something different.\n"
        else:
            prefix_question = ""

        action = Action("skip")
        if self.answer is not None:                                  # remember it only when it is played
            self.history_of_actions.append(f"{obs.elapsed_s:.1f} s: {self.answer}")
            self.history_of_actions = self.history_of_actions[-5:]   # a longer question is a slower answer
            action, self.answer = to_action(self.answer, obs.info), None

        self.prev_screenshot = obs.image

        # Both questions are written here, on the main thread, so the threads never read the history list.
        texts = dict(description=obs.info.get("description", ""),
                     controls=obs.info.get("controls", ""),
                     history="\n".join(self.history_of_actions) or "nothing yet",
                     plan=self.plan or "no plan yet",
                     stuck=prefix_question)

        if not self.thinking:                                        # the actor is free: ask about this screenshot
            self.thinking = True
            threading.Thread(target=self.think, daemon=True,
                             args=(obs.image, QUESTION.format(**texts), obs.elapsed_s, self.game)).start()

        # The coach is asked at the start of a game, every 15 s, or sooner when the screen is stuck.
        since = None if self.coach_asked_at is None else obs.elapsed_s - self.coach_asked_at
        due = since is None or since >= COACH_EVERY_S or (stuck and since >= COACH_MIN_GAP_S)
        if due and not self.coach_thinking:
            self.coach_thinking, self.coach_asked_at = True, obs.elapsed_s
            threading.Thread(target=self.coach, daemon=True,
                             args=(obs.image, COACH_QUESTION.format(**texts), obs.elapsed_s, self.game)).start()
        return action

    def think(self, picture, question, asked_at, game):
        """The actor. Runs on its own thread: ask the model, keep its answer for the next step()."""
        try:
            answer = ask(picture, question, INSTRUCTIONS, 24, one_line=True)   # a command is short
            if game == self.game:                                    # still the same game
                self.answer = answer
                print(f"screenshot from {asked_at:5.1f} s | answer at {self.game_time:5.1f} s | {answer!r}", flush=True)
        except Exception as error:                                   # model not running, or too slow
            print(f"no answer from the model: {error!r}", flush=True)
            time.sleep(2)                                            # don't ask again straight away
        finally:
            self.thinking = False

    def coach(self, picture, question, asked_at, game):
        """The coach. Runs on its own thread: ask for three lines and keep the PLAN one. It presses nothing."""
        try:
            reply = ask(picture, question, COACH_INSTRUCTIONS, COACH_TOKENS, one_line=False)
            plans = [line[5:].strip() for line in reply.splitlines() if line.upper().startswith("PLAN:")]
            if game != self.game:                                    # the game changed while the coach was thinking
                return
            if plans and plans[0]:
                self.plan = plans[0][:300]
                print(f"COACH screenshot from {asked_at:5.1f} s | plan at {self.game_time:5.1f} s | {self.plan}", flush=True)
            else:                                                    # no PLAN line: keep the old plan
                print(f"COACH reply without a plan: {reply[:120]!r}", flush=True)
        except Exception as error:
            print(f"no answer from the coach: {error!r}", flush=True)
        finally:
            self.coach_thinking = False
