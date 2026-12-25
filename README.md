# 🤖 Agentic Chatbot

LangGraph-based stateful chatbot with tool calling (Tavily web search), persistent memory (SqliteSaver), token trimming (trim_messages), FastAPI backend, Streamlit UI, and cloud deployment.

## 🏗️ Architecture

Streamlit UI → FastAPI → LangGraph Agent → Groq LLM / Tavily Tools
                                      ↓
                              SqliteSaver (memory)
                                      ↓
                              trim_messages (token control)

## 📁 Folder Structure

```text
agentic-chatbot/
├── .github/workflows/ci.yml
├── app/
│   ├── __init__.py
│   ├── backend.py
│   ├── api.py
│   └── frontend.py
├── tests/
│   ├── __init__.py
│   └── test_memory.py
├── .env.example
├── .gitignore
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md

Component	URL
Live Demo (Streamlit UI)	  https://langgraph-agentic-chatbot-earx2diar2gh6yxg2spacp.streamlit.app/
Backend API (Render)	      https://langgraph-agentic-chatbot-p1wh.onrender.com
API Health Check	          https://langgraph-agentic-chatbot-p1wh.onrender.com/health
API Docs (Swagger)	        https://langgraph-agentic-chatbot-p1wh.onrender.com/docs
GitHub Repo	                https://github.com/rajan7838/langgraph-agentic-chatbot
