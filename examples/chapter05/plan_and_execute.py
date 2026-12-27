"""Replan a travel-time calculation after a missing lookup."""


class PlanAndExecute:
    def __init__(self, max_replans=1):
        self.max_replans = max_replans
        self.trace = []

    def _replan(self, task, executed, old_remaining):
        if executed[-1][0] != "lookup":
            raise ValueError("No alternative")
        return ["fact_card", *old_remaining]

    def run(self, task, lookup=lambda: None):
        remaining, replans = ["lookup", "divide"], 0
        self.trace.clear()
        distance = None
        while remaining:
            step = remaining.pop(0)
            if step == "divide":
                if distance is None:
                    raise ValueError("Missing distance")
                seconds = distance * 1000 / 299792458
                self.trace.append((step, seconds))
                return seconds
            distance = lookup() if step == "lookup" else 384400
            self.trace.append((step, distance))
            if distance is None:
                if replans >= self.max_replans:
                    raise RuntimeError("Replan limit reached")
                remaining = self._replan(task, self.trace, remaining)
                replans += 1


if __name__ == "__main__":
    planner = PlanAndExecute()
    print(planner.run("Light travel time to the Moon"), planner.trace)
