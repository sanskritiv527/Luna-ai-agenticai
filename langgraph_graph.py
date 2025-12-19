# langgraph_graph.py
import json
import time
from typing import Any, Dict, List, TypedDict
from langgraph.graph import StateGraph

from langgraph.runtime import Runtime
from langgraph.graph.state import CompiledStateGraph

from agentic.agents import Planner, Fetcher, Executor, Critic
from agentic.agents import DataStore, CyclePredictor, PhaseRecommender, DailyInsightsAgent, ChatAgent, PmsDetector
# langgraph_graph.py
# langgraph_graph.py
"""
LangGraph integration with a safe fallback.

- If `langgraph` is installed, uses StateGraph and compiled.invoke(...)
- Otherwise provides a tiny local fallback runner so run_task_graph() and
  run_cycle_graph() still work during development.
"""

import json
from typing import Any, Dict, Callable, List

# Try to import langgraph; if unavailable, we'll use a local fallback.
try:
    # Use standard imports for latest LangGraph
    from langgraph.graph import StateGraph, START, END
    from langgraph.graph.state import CompiledStateGraph

    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False
except Exception:
    HAS_LANGGRAPH = False

# Import your agents (these must exist)
from agentic.agents import Planner, Fetcher, Executor, Critic
from agentic.agents import DataStore, CyclePredictor, PhaseRecommender, DailyInsightsAgent, ChatAgent

planner = Planner()
fetcher = Fetcher()
executor = Executor()
critic = Critic()
pms_detector = PmsDetector()


def _ensure_state_keys(state: Dict[str, Any]):
    state.setdefault("input", {})
    state.setdefault("tasks", [])
    state.setdefault("task_index", 0)
    state.setdefault("history", [])


# --- Node implementations (pure Python functions) ---
def planner_node(state: Dict[str, Any], config=None, runtime=None):
    _ensure_state_keys(state)
    goal = state["input"].get("goal", "")
    tasks = planner.plan(goal)
    state["tasks"] = tasks
    return state


def fetcher_node(state: Dict[str, Any], config=None, runtime=None):
    _ensure_state_keys(state)
    idx = state["task_index"]
    tasks = state.get("tasks", [])
    if idx >= len(tasks):
        return state
    task = tasks[idx]
    ctx = fetcher.fetch(task)
    state.setdefault("current", {})["context"] = ctx
    return state


def executor_node(state: Dict[str, Any], config=None, runtime=None):
    _ensure_state_keys(state)
    idx = state["task_index"]
    tasks = state.get("tasks", [])
    if idx >= len(tasks):
        return state
    
    # RATE LIMIT THROTTLE
    # Sleep for 1 second to prevent hitting Groq's Request-Per-Minute limit
    time.sleep(1.0) 
    
    task = tasks[idx]
    ctx = state.get("current", {}).get("context", {})
    out = executor.execute(task, ctx)
    state["history"].append({"task": task, "result": out})
    return state


def critic_node(state: Dict[str, Any], config=None, runtime=None):
    _ensure_state_keys(state)
    idx = state["task_index"]
    if idx >= len(state.get("tasks", [])):
        return state
    last = state["history"][-1] if state["history"] else {}
    task = last.get("task")
    res = last.get("result", {})
    verdict = critic.evaluate(task, res)
    last["verdict"] = verdict
    # advance index to next task
    state["task_index"] += 1
    return state


def done_node(state: Dict[str, Any], config=None, runtime=None):
    return state


def predict_node(state: Dict[str, Any], config=None, runtime=None):
    store = DataStore()
    predictor = CyclePredictor(store=store)
    # Ensure we handle cases where input might be None
    user_id = state.get("input", {}).get("user_id", "demo_user")
    pred = predictor.predict(user_id=user_id)
    state["cycle_prediction"] = pred
    return state


def recommend_node(state: Dict[str, Any], config=None, runtime=None):
    rec = PhaseRecommender().recommendations_for(state.get("cycle_prediction", {}).get("phase", "follicular"))
    state["cycle_recommendations"] = rec
    return state


def insights_node(state: Dict[str, Any], config=None, runtime=None):
    daily = DailyInsightsAgent()
    user_id = state.get("input", {}).get("user_id", "demo_user")
    insights = daily.daily_insights(user_id=user_id)
    state["cycle_insights"] = insights
    return state


def pms_node(state: Dict[str, Any], config=None, runtime=None):
    pms_data = pms_detector.detect(user_id=state.get("input", {}).get("user_id", "demo_user"))
    state["pms_detection"] = pms_data
    return state


# ------------------------------
# If langgraph is available — build real graphs
# ------------------------------
if HAS_LANGGRAPH:
    def build_task_graph() -> CompiledStateGraph:
        g = StateGraph(Dict[str, Any])
        g.add_node("planner", planner_node)
        g.add_node("fetcher", fetcher_node)
        g.add_node("executor", executor_node)
        g.add_node("critic", critic_node)
        g.add_node("done", done_node)

        # FIX: Use START edge instead of set_entry_point
        g.add_edge(START, "planner")

        g.add_edge("planner", "fetcher")
        g.add_edge("fetcher", "executor")
        g.add_edge("executor", "critic")

        # conditional loop: critic -> fetcher until tasks consumed
        def loop_cond(state, config=None, runtime=None):
            tasks = state.get("tasks", [])
            idx = state.get("task_index", 0)
            if idx < len(tasks):
                return "fetcher"
            return "done"

        g.add_conditional_edges("critic", loop_cond)
        
        return g.compile()

    def build_cycle_graph() -> CompiledStateGraph:
        g = StateGraph(Dict[str, Any])
        g.add_node("predict", predict_node)
        g.add_node("pms", pms_node)
        g.add_node("recommend", recommend_node)
        g.add_node("insights", insights_node)
        g.add_node("done", done_node)
        
        # FIX: Use START edge instead of set_entry_point
        g.add_edge(START, "predict")

        g.add_edge("predict", "pms")
        g.add_edge("pms", "recommend")
        g.add_edge("recommend", "insights")
        g.add_edge("insights", "done")
        
        return g.compile()

    def run_task_graph(goal: str = "Create a short plan"):
        compiled = build_task_graph()
        init_state = {"input": {"goal": goal}, "tasks": [], "task_index": 0, "history": []}
        return compiled.invoke(init_state)

    def run_cycle_graph(user_id: str = "demo_user"):
        compiled = build_cycle_graph()
        init_state = {"input": {"user_id": user_id}}
        return compiled.invoke(init_state)


# ------------------------------
# Fallback simple runner when langgraph is NOT available
# ------------------------------
else:
    def _simple_run_nodes(nodes: List[Callable[[Dict], Dict]], init_state: Dict[str, Any]) -> Dict[str, Any]:
        state = init_state
        for n in nodes:
            state = n(state, None, None)
        return state

    def run_task_graph(goal: str = "Create a short plan"):
        # Emulate planner -> (fetch->exec->critic)* loop
        state = {"input": {"goal": goal}, "tasks": [], "task_index": 0, "history": []}
        # planner
        state = planner_node(state)
        # loop over tasks
        while state.get("task_index", 0) < len(state.get("tasks", [])):
            state = fetcher_node(state)
            state = executor_node(state)
            state = critic_node(state)
        return state

    def run_cycle_graph(user_id: str = "demo_user"):
        state = {"input": {"user_id": user_id}}
        state = predict_node(state)
        state = pms_node(state)
        state = recommend_node(state)
        state = insights_node(state)
        return state


# Make run_task_graph and run_cycle_graph available at module level
__all__ = ["run_task_graph", "run_cycle_graph", "HAS_LANGGRAPH", "planner", "fetcher", "executor", "critic"]