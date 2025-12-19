# streamlit_app.py - FINAL STABLE VERSION (Tabs Fixed + Emoji Fixed)
import sys
import os
from pathlib import Path
import json
import dotenv
from datetime import datetime, timedelta
import streamlit as st

# --- 1. CONFIGURATION ---
st.set_page_config(
    page_title="Luna AI", 
    page_icon="🌙", 
    layout="centered", 
    initial_sidebar_state="expanded"
)

# Load environment variables
dotenv.load_dotenv(override=True)

# Add current folder to system path so imports work correctly
current_dir = Path(__file__).parent.resolve()
parent_dir = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

# --- 2. IMPORTS ---
try:
    from streamlit_calendar import calendar
except ImportError:
    st.warning("Install `streamlit-calendar` for full dashboard features: `pip install streamlit-calendar`")
    calendar = None
    
from agentic.langgraph_graph import run_cycle_graph, run_task_graph
from agentic.agents import (
    DataStore, ChatAgent, PmsDetector, CyclePredictor, PhaseRecommender,
    NutritionAgent, FitnessAgent, PsychologyAgent, ExplicitStatePredictor
)
from agentic.auth import AuthManager

# --- 3. PAGE STYLING ---
def setup_page_style():
    st.markdown("""
    <style>
    /* 1. Main Background */
    .stApp { background-color: #fdfdfd; color: #333333; }
    
    /* 2. Custom Metric Cards */
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #eeeeee;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        margin-bottom: 10px;
    }
    .metric-value { font-size: 1.6rem; font-weight: bold; color: #E75480; }
    .metric-label { font-size: 0.85rem; color: #666; text-transform: uppercase; margin-top: 5px; }
    
    /* 3. Tabs Styling */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { background-color: #f0f2f6; border-radius: 5px; padding: 8px 16px; transition: all 0.2s; }
    .stTabs [aria-selected="true"] { background-color: #E75480; color: white; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)
setup_page_style()

# --- 4. VISUALS ---
def render_cycle_visual(current_day, length, phase):
    # Use HTML/CSS for better visual quality
    progress_percent = (current_day / length) if length > 0 else 0
    
    svg_markup = f"""
    <div style="text-align:center; margin-bottom:20px; position:relative; width:220px; height:220px; margin: 0 auto;">
        <svg width="220" height="220" viewBox="0 0 220 220" style="position:absolute; top:0; left:0;">
            <circle cx="110" cy="110" r="90" stroke="#f0f0f0" stroke-width="15" fill="none" />
            <circle cx="110" cy="110" r="90" stroke="#E75480" stroke-width="15" fill="none" 
                stroke-dasharray="{progress_percent * 565} 565" transform="rotate(-90 110 110)" stroke-linecap="round" />
        </svg>
        <div style="position:absolute; top:50%; left:50%; transform:translate(-50%, -50%);">
            <div style="font-size: 14px; color: #888; text-transform: uppercase;">Cycle Day</div>
            <div style="font-size: 40px; font-weight: bold; color: #333; line-height: 1;">{current_day}</div>
        </div>
        <div style="position:absolute; bottom:-20px; left:50%; transform:translateX(-50%); font-weight:bold; color:#E75480;">
            {phase.capitalize()} Phase
        </div>
    </div>
    """
    st.markdown(svg_markup, unsafe_allow_html=True)


# --- 5. AUTH & STATE ---
if "authenticated" not in st.session_state: st.session_state["authenticated"] = False
if "user_id" not in st.session_state: st.session_state["user_id"] = None
if "model" not in st.session_state: st.session_state["model"] = os.getenv("MODEL", "llama-3.3-70b-versatile")
if "provider" not in st.session_state: st.session_state["provider"] = os.getenv("LLM_PROVIDER", "groq")
if "calculated_state" not in st.session_state: st.session_state["calculated_state"] = {}


def login_page():
    st.title("🌙 Luna AI Login")
    tab1, tab2 = st.tabs(["Login", "Sign Up"])
    auth = AuthManager()
    
    with tab1:
        with st.form("login"):
            u = st.text_input("Username", key="login_u")
            p = st.text_input("Password", type="password", key="login_p")
            if st.form_submit_button("Login"):
                success, msg = auth.login_user(u, p)
                if success:
                    st.session_state.authenticated = True
                    st.session_state.user_id = u
                    st.session_state.user_name = msg
                    st.success(f"Welcome back, {msg}!")
                    st.rerun()
                else: st.error(msg)
    
    with tab2:
        with st.form("signup"):
            u = st.text_input("Username", key="signup_u")
            n = st.text_input("Name", key="signup_n")
            p = st.text_input("Password", type="password", key="signup_p")
            if st.form_submit_button("Sign Up"):
                success, msg = auth.register_user(u, p, n)
                if success: st.success("Account created! You can now log in.")
                else: st.error(msg)


def main_app():
    user_id = st.session_state.user_id
    store = DataStore()
    predictor = CyclePredictor(store)
    
    # Calculate state once at the start
    try:
        state = predictor.predict(user_id)
        st.session_state.calculated_state = state
    except Exception as e:
        st.error(f"Error calculating cycle: {e}")
        state = {"phase": "Unknown", "cycle_day": 1, "avg_cycle_length": 28, "predicted_next_period": datetime.now().isoformat(), "predicted_ovulation": datetime.now().isoformat()}

    # Init Experts
    nutri = NutritionAgent(st.session_state.model)
    fit = FitnessAgent(st.session_state.model)
    psych = PsychologyAgent(st.session_state.model)
    
    # --- SIDEBAR ---
    with st.sidebar:
        st.header("⚙️ Configuration")
        st.write(f"Logged in as: **{st.session_state.user_name}**")
        
        # LLM Settings
        st.subheader("LLM Settings")
        st.selectbox("LLM Provider", ["groq"], key="provider")
        st.selectbox("Groq Model", ["llama-3.3-70b-versatile", "llama3-8b-8192"], key="model")
        
        st.markdown("---")
        if st.button("Log Out", type="primary"): 
            st.session_state.authenticated = False
            st.rerun()
        if st.button("Clear All History"):
            store.clear_user_history(user_id)
            st.session_state.messages = []
            st.success("History cleared!")
            st.rerun()


    # --- MAIN APP HEADER ---
    c1, c2 = st.columns([3, 1])
    with c1: 
        st.title("🌸 Luna AI Assistant")
    with c2: 
        # FIX: Replaced broken image link with Emoji
        st.markdown("<h1 style='text-align: center;'>🌙</h1>", unsafe_allow_html=True) 


    # --- TABS DEFINITION (This was likely missing before!) ---
    tab_dash, tab_health, tab_agent, tab_chat = st.tabs([
        "📊 Dashboard", "❤️ Health Hub", "🤖 Agent Tasks", "💬 Chat"
    ])

    # 1. DASHBOARD
    with tab_dash:
        st.header("Your Cycle Overview")
        col_viz, col_stats = st.columns([1, 2])
        
        with col_viz: 
            render_cycle_visual(state["cycle_day"], state["avg_cycle_length"], state["phase"])
        
        with col_stats:
            c1, c2, c3 = st.columns(3)
            with c1: st.markdown(f'<div class="metric-card"><div class="metric-label">Cycle Day</div><div class="metric-value">{state["cycle_day"]}</div></div>', unsafe_allow_html=True)
            with c2: st.markdown(f'<div class="metric-card"><div class="metric-label">Next Period</div><div class="metric-value">{state["predicted_next_period"].split("T")[0]}</div></div>', unsafe_allow_html=True)
            with c3: st.markdown(f'<div class="metric-card"><div class="metric-label">Ovulation</div><div class="metric-value">{state["predicted_ovulation"].split("T")[0]}</div></div>', unsafe_allow_html=True)
            
            st.subheader("Log Cycle Data")
            with st.expander("Update Last Period Start"):
                with st.form("calib"):
                    new_start_date = st.date_input("Period Start Date", datetime.now().date())
                    if st.form_submit_button("Log New Period"):
                        store.append_user_log(user_id, {"period_start": new_start_date.isoformat()})
                        st.success("Logged! Refreshing...")
                        st.rerun()
        
        st.subheader("Cycle Calendar")
        if calendar:
            evts = []
            evts.append({"title": "Period Expected", "start": state["predicted_next_period"].split("T")[0], "color": "#FF6B6B"})
            
            if store.client:
                logs = store.users.find_one({"user_id": user_id}).get("logs", [])
                for l in logs:
                    if "period_start" in l: 
                        date_str = l["period_start"].split("T")[0]
                        if not any(e["start"] == date_str and e["title"] == "Period" for e in evts):
                             evts.append({"title": "Period", "start": date_str, "color": "#E75480"})

            calendar(events=evts, options={"initialView": "dayGridMonth", "height": 450}, key="full_calendar")
        else:
            st.info("Calendar unavailable.")


    # 2. HEALTH HUB
    with tab_health:
        st.header(f"Health Guide: {state['phase'].capitalize()} Phase")
        
        col_n, col_f, col_p = st.columns(3)
        
        with col_n:
            st.subheader("🥗 Nutrition")
            if st.button("Generate Meal Plan", key="btn_nutri"):
                with st.spinner("Consulting nutritionist..."): 
                    st.session_state.nutri_advice = nutri.get_advice(state["phase"])
            if "nutri_advice" in st.session_state:
                st.info(st.session_state.nutri_advice)
        
        with col_f:
            st.subheader("💪 Fitness")
            if st.button("Generate Workout", key="btn_fit"):
                with st.spinner("Consulting coach..."): 
                    st.session_state.fit_advice = fit.get_workout(state["phase"])
            if "fit_advice" in st.session_state:
                st.success(st.session_state.fit_advice)

        with col_p:
            st.subheader("🧠 Psychology")
            mood = st.select_slider("How are you feeling?", ["Low", "Okay", "Good", "Great"], key="mood_slider")
            if st.button("Get Insight", key="btn_psych"):
                with st.spinner("Consulting expert..."): 
                    st.session_state.psych_advice = psych.get_mindset(state["phase"], mood)
            if "psych_advice" in st.session_state:
                st.warning(st.session_state.psych_advice)


    # 3. AGENT TASKS
    with tab_agent:
        st.header("🤖 Advanced Agent Workflows")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Cycle Graph")
            if st.button("Run Cycle Graph", key="btn_cycle_graph"):
                with st.spinner("Running cycle workflow..."): 
                    st.json(run_cycle_graph(user_id))
        with c2:
            st.subheader("Task Graph")
            task = st.text_input("Task Goal", "Create a 3-step wellness plan")
            if st.button("Run Task Planner", key="btn_task_graph"):
                with st.spinner("Running task workflow..."): 
                    st.json(run_task_graph(task))


    # 4. CHAT
    with tab_chat:
        st.header("Chat with Luna")
        
        if "messages" not in st.session_state:
            st.session_state.messages = store.load_chat_history(user_id)

        for m in st.session_state.messages:
            with st.chat_message(m["role"]): st.write(m["content"])
        
        if prompt := st.chat_input("Ask Luna anything..."):
            st.chat_message("user").write(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    if st.session_state.calculated_state:
                        custom_predictor = ExplicitStatePredictor(st.session_state["calculated_state"])
                        chat_agent = ChatAgent(predictor=custom_predictor, store=store)
                    else:
                        chat_agent = ChatAgent(store=store)

                    model = st.session_state.model 
                    response_data = chat_agent.answer(user_id, prompt, model=model)
                    response_text = response_data.get("answer", "")

                    if not response_text or "Error" in response_text:
                         response_text = f"Connection Issue: {response_text}. Check API Key."

                    st.markdown(response_text)
                    st.session_state.messages.append({"role": "assistant", "content": response_text})
                    store.save_chat_history(user_id, st.session_state.messages)

# --- APP START ---
if st.session_state["authenticated"]:
    main_app()
else:
    login_page()