# orchestrator.py
import time
from agentic.agents import Planner, Fetcher, Executor, Critic
class Orchestrator:
    def __init__(self, max_iter:int=5, logger=None):
        self.planner = Planner()
        self.fetcher = Fetcher()
        self.executor = Executor()
        self.critic = Critic()
        self.max_iter = max_iter
        self.logger = logger or (lambda *args, **kwargs: print(*args, **kwargs))
    def run(self, goal: str):
        self.logger(f"[Orchestrator] Starting run for goal: {goal}")
        tasks = self.planner.plan(goal)
        self.logger(f"[Planner] Tasks: {tasks}")
        history = []
        it = 0
        for task in tasks:
            if it >= self.max_iter:
                self.logger("[Orchestrator] Max iterations reached.")
                break
            ctx = self.fetcher.fetch(task)
            self.logger(f"[Fetcher] Context: {ctx}")
            res = self.executor.execute(task, ctx)
            self.logger(f"[Executor] Result: {res}")
            verdict = self.critic.evaluate(task, res)
            self.logger(f"[Critic] Verdict: {verdict}")
            history.append({"task": task, "context": ctx, "result": res, "verdict": verdict})
            it += 1
            time.sleep(0.3)
        self.logger("[Orchestrator] Run finished.")
        return history
