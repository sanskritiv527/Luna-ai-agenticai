# demo_cycle.py - simple script to exercise cycle agents
import sys
import os
from pathlib import Path

# --- FIX 1: Path setup so "agentic" imports work ---
current_dir = Path(__file__).parent.resolve()
parent_dir = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

from datetime import datetime, timedelta
from agentic.agents import DataStore, ChatAgent
# --- FIX 2: Import the correct function for cycles ---
# Your Orchestrator class doesn't have cycle logic, so we use the graph runner instead.
from agentic.langgraph_graph import run_cycle_graph 

USER_ID = "demo_user"
store = DataStore()
today = datetime.now().date()

# Setup seed data
seed_starts = [
    (today - timedelta(days=90)).isoformat(),
    (today - timedelta(days=62)).isoformat(),
    (today - timedelta(days=34)).isoformat(),
    (today - timedelta(days=6)).isoformat(),
]
for s in seed_starts:
    store.append_user_log(USER_ID, {"period_start": s})

print(f"Running cycle analysis for {USER_ID}...")

# --- FIX 3: Use run_cycle_graph instead of orch.run_cycle_workflow ---
report = run_cycle_graph(user_id=USER_ID)

print("\n--- Cycle Prediction Report ---")
# Note: The structure of 'report' depends on if it came from LangGraph or the fallback.
# The fallback returns state dict with keys: cycle_prediction, cycle_recommendations, etc.
print("Prediction:", report.get("cycle_prediction", report.get("prediction", "No data")))
print("Recommendations:", report.get("cycle_recommendations", report.get("recommendations", "No data")))

if "cycle_insights" in report:
    print("Summary:", report["cycle_insights"].get("summary"))

print("\n--- Chat Test ---")
chat = ChatAgent()
ans = chat.answer(USER_ID, "Why am I feeling tired lately?")
print("Chat reply:\n", ans["answer"])