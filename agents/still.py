from gga.protocol import Action


class Agent:
    def __init__(self):
        self.turn = 0

    def step(self, obs, tools):
        self.turn += 1
        # 25 turns is about 5 seconds
        if self.turn % 25 == 1:
            return Action("press_key", {"key": "Space"})
        key = "ArrowLeft" if self.turn % 10 < 5 else "ArrowRight"
        return Action("press_key", {"key": key, "hold_ms": 100})