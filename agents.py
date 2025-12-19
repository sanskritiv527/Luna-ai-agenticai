# agentic/agents.py - FIXED (Circular Import Removed)
import os
import json
import requests
import pymongo
import certifi
from typing import List, Dict, Optional, Any
from dotenv import load_dotenv
from datetime import datetime, timedelta
from tenacity import retry, stop_after_attempt, wait_random_exponential, retry_if_exception_type

load_dotenv(override=True)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
DEFAULT_GROQ_MODEL = os.getenv("MODEL", "llama-3.3-70b-versatile")

# ======================================================
# 1. INFRASTRUCTURE (API & DB)
# ======================================================
class GroqRateLimitError(Exception): pass

@retry(
    retry=retry_if_exception_type(GroqRateLimitError),
    wait=wait_random_exponential(multiplier=1, max=60),
    stop=stop_after_attempt(6)
)
def groq_chat_completion(messages: List[Dict], model: str = DEFAULT_GROQ_MODEL, temperature: float = 0.7) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key: return "Error: Missing API Key"

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": temperature}

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        if resp.status_code == 429: raise GroqRateLimitError("Rate limit exceeded")
        if resp.status_code >= 500: raise GroqRateLimitError("Groq Server Error")
        if resp.status_code == 200: return resp.json()["choices"][0]["message"]["content"]
        return f"(Error: {resp.status_code} - {resp.text})"
    except requests.exceptions.RequestException as e:
        raise GroqRateLimitError(f"Network error: {e}")

class DataStore:
    def __init__(self, path: Optional[str] = None):
        uri = os.getenv("MONGODB_URI")
        if not uri:
            print("⚠️ WARNING: MONGODB_URI not found.")
            self.client = None
        else:
            try:
                self.client = pymongo.MongoClient(uri, tlsAllowInvalidCertificates=True)
                self.db = self.client["luna_db"]
                self.users = self.db["users"]
                self.client.admin.command('ping') 
            except Exception as e:
                print(f"❌ MongoDB Connection Error: {e}")
                self.client = None

    def load(self) -> Dict:
        if not self.client: return {"users": {}}
        all_data = {"users": {}}
        for doc in self.users.find({}):
            if "user_id" in doc:
                uid = doc["user_id"]
                doc.pop("_id", None)
                all_data["users"][uid] = doc
        return all_data

    def append_user_log(self, user_id: str, entry: Dict):
        if not self.client: return
        self.users.update_one({"user_id": user_id}, {"$push": {"logs": entry}}, upsert=True)

    def load_chat_history(self, user_id: str) -> List[Dict]:
        if not self.client: return []
        doc = self.users.find_one({"user_id": user_id})
        return doc.get("chat_history", []) if doc else []

    def save_chat_history(self, user_id: str, messages: List[Dict]):
        if not self.client: return
        # Limit history to prevent overflow
        self.users.update_one({"user_id": user_id}, {"$set": {"chat_history": messages[-20:]}}, upsert=True)

    def clear_user_history(self, user_id: str):
        if not self.client: return
        self.users.update_one({"user_id": user_id}, {"$set": {"logs": [], "chat_history": []}})


# ======================================================
# 2. TASK AGENTS (Used for LangGraph Planner/Executor)
# ======================================================
class Planner:
    def __init__(self, model: Optional[str] = None):
        self.model = model or DEFAULT_GROQ_MODEL
    def plan(self, goal: str) -> List[str]:
        messages = [
            {"role": "system", "content": "Split the goal into 3-5 short tasks. Return numbered list only."},
            {"role": "user", "content": f"Goal: {goal}"},
        ]
        try:
            out = groq_chat_completion(messages, model=self.model)
            tasks = []
            for line in out.splitlines():
                line = line.strip()
                if line and line[0].isdigit() and "." in line:
                    tasks.append(line.split(".", 1)[1].strip())
            return tasks or [goal]
        except: return [goal]

class Fetcher:
    def fetch(self, task: str) -> Dict:
        return {"task": task, "context": f"Simulated context data for '{task}'"}

class Executor:
    def __init__(self, model: Optional[str] = None):
        self.model = model or DEFAULT_GROQ_MODEL
    def execute(self, task: str, context: Dict) -> Dict:
        prompt = f"Task: {task}\nContext: {context.get('context')}\nProvide a short 1-sentence result."
        messages = [{"role": "user", "content": prompt}]
        try:
            out = groq_chat_completion(messages, model=self.model)
            return {"result": out, "success": True}
        except Exception as e:
            return {"result": f"Error: {e}", "success": False}

class Critic:
    def evaluate(self, task: str, result: Dict) -> Dict:
        return {"accepted": True, "notes": "Passed automatic review."}


# ======================================================
# 3. CORE LUNA AGENTS (Cycle Logic & Chat)
# ======================================================
class CyclePredictor:
    def __init__(self, store: Optional[DataStore] = None):
        self.store = store or DataStore()

    def predict(self, user_id: str) -> Dict:
        user_doc = self.store.users.find_one({"user_id": user_id}) if self.store.client else {}
        logs = user_doc.get("logs", []) if user_doc else []
        
        dates = sorted(list(set([
            datetime.fromisoformat(l["period_start"]).date() 
            for l in logs if "period_start" in l
        ])))
        
        today = datetime.now().date()
        if len(dates) < 2:
            avg = 28
            last_start = dates[-1] if dates else today - timedelta(days=28)
        else:
            last_start = dates[-1]
            cycle_lengths = [(dates[i] - dates[i-1]).days for i in range(1, len(dates))]
            avg = round(sum(cycle_lengths) / len(cycle_lengths))
            if not (21 <= avg <= 40): avg = 28

        next_start = last_start + timedelta(days=avg)
        ovulation = next_start - timedelta(days=14)
        cycle_day = (today - last_start).days % avg + 1

        if cycle_day <= 7: phase = "menstrual"
        elif cycle_day <= 13: phase = "follicular"
        elif cycle_day <= 16: phase = "ovulation"
        else: phase = "luteal"

        return {"phase": phase, "cycle_day": int(cycle_day), "avg_cycle_length": int(avg), 
                "predicted_next_period": next_start.isoformat(), "predicted_ovulation": ovulation.isoformat(), 
                "last_period_start": last_start.isoformat()}

class ExplicitStatePredictor:
    def __init__(self, state: Dict[str, Any]): self.state = state
    def predict(self, user_id: str) -> Dict: return self.state

class PhaseRecommender:
    def recommendations_for(self, phase: str) -> Dict:
        return {"recommendations": ["Stay hydrated", "Get some rest"]}

class DailyInsightsAgent:
    def __init__(self, store: Optional[DataStore] = None):
        self.predictor = CyclePredictor(store)
        self.recommender = PhaseRecommender()

    def daily_insights(self, user_id: str = "user") -> Dict:
        pred = self.predictor.predict(user_id)
        rec = self.recommender.recommendations_for(pred.get("phase"))
        summary = f"Today is cycle day {pred.get('cycle_day')} ({pred.get('phase')})."
        return {"prediction": pred, "recommendations": rec, "summary": summary}

class ChatAgent:
    def __init__(self, store: Optional[DataStore] = None, predictor=None):
        self.store = store or DataStore()
        self.predictor = predictor or CyclePredictor(self.store)

    def answer(self, user_id: str, query: str, model: str = DEFAULT_GROQ_MODEL) -> Dict:
        state = self.predictor.predict(user_id)
        history = self.store.load_chat_history(user_id)[-10:]
        
        system = (
            f"You are Luna, a warm and empathetic menstrual health assistant. "
            f"User Status: Day {state['cycle_day']} ({state['phase']}). "
            f"Keep answers concise, supportive, and focus on cycle-syncing advice."
        )
        messages = [{"role": "system", "content": system}] + history + [{"role": "user", "content": query}]
        
        try:
            return {"answer": groq_chat_completion(messages, model=model)}
        except Exception as e:
            return {"answer": f"I'm sorry, the LLM is unavailable: {e}"}

class PmsDetector:
    def __init__(self, store: Optional[DataStore] = None): pass
    def detect(self, user_id): return {"is_in_pms_window": False}


# ======================================================
# 4. HEALTH EXPERTS (NEW FEATURES)
# ======================================================
class NutritionAgent:
    def __init__(self, model: Optional[str] = None):
        self.model = model or DEFAULT_GROQ_MODEL
    def get_advice(self, phase: str, mood: str = "Neutral") -> str:
        prompt = (f"You are a cycle-syncing nutritionist. User is in {phase} phase, feeling {mood}. "
                  "Suggest 3 nutrient-dense foods and 1 simple meal idea. Be concise.")
        return groq_chat_completion([{"role": "user", "content": prompt}], model=self.model)

class FitnessAgent:
    def __init__(self, model: Optional[str] = None):
        self.model = model or DEFAULT_GROQ_MODEL
    def get_workout(self, phase: str) -> str:
        prompt = (f"You are a fitness coach. User is in {phase} phase. "
                  "Recommend a workout type and intensity. Explain why.")
        return groq_chat_completion([{"role": "user", "content": prompt}], model=self.model)

class PsychologyAgent:
    def __init__(self, model: Optional[str] = None):
        self.model = model or DEFAULT_GROQ_MODEL
    def get_mindset(self, phase: str, mood: str = "Neutral") -> str:
        prompt = (f"You are a psychology expert. User is in {phase} phase, feeling {mood}. "
                  "Provide a psychological insight and 1 journaling prompt.")
        return groq_chat_completion([{"role": "user", "content": prompt}], model=self.model)