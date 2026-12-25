import os
import sys
import uuid

# 1. First add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# 2. Then import app module
import requests
import streamlit as st
from app.backend import Config, check_guardrails

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/chat")

st.set_page_config(page_title=Config.PAGE_TITLE, page_icon="🤖", layout="wide")
st.header(f"🤖 {Config.PAGE_TITLE}")
st.divider()

# --- Session state ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# --- Sidebar ---
with st.sidebar:
    st.subheader("⚙️ Settings")
    model = st.selectbox("Model", Config.GROQ_MODEL_OPTIONS)
    groq_key = st.text_input("GROQ API KEY", type="password")
    usecase = st.selectbox("Usecase", Config.USECASE_OPTIONS)

    tavily_key = ""
    if usecase == "Chatbot With Web":
        tavily_key = st.text_input("TAVILY API KEY", type="password")

    st.divider()
    st.caption(f"Thread: {st.session_state.thread_id[:8]}...")

    if st.button("🔄 New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

# --- Show chat history ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# --- Chat input ---
user_msg = st.chat_input("Type your message...")

if user_msg:
    if not groq_key:
        st.error("⚠️ Enter GROQ API KEY")
    elif usecase == "Chatbot With Web" and not tavily_key:
        st.error("⚠️ Enter TAVILY API KEY")
    elif not check_guardrails(user_msg):
        st.error("🛡️ Guardrail Alert")
    else:
        st.session_state.messages.append({"role": "user", "content": user_msg})
        with st.chat_message("user"):
            st.write(user_msg)

        payload = {
            "message": user_msg,
            "groq_api_key": groq_key,
            "model_name": model,
            "usecase": usecase,
            "tavily_api_key": tavily_key or None,
            "thread_id": st.session_state.thread_id,
        }

        with st.spinner("Thinking..."):
            try:
                res = requests.post(API_URL, json=payload, timeout=120)
                if res.status_code == 200:
                    reply = res.json()["reply"]
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                    with st.chat_message("assistant"):
                        st.write(reply)
                else:
                    st.error(f"Error {res.status_code}: {res.text}")
            except requests.exceptions.ConnectionError:
                st.error("❌ API server not running. Start with: uvicorn app.api:app --reload")