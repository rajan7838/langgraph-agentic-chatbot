import logging
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.backend import run_agent

logger = logging.getLogger("agentic_chatbot_api")

app = FastAPI()


class ChatRequest(BaseModel):
    message: str
    groq_api_key: str
    model_name: str = "openai/gpt-oss-20b"
    usecase: str = "Basic Chatbot"
    tavily_api_key: Optional[str] = None
    thread_id: str = "default"


class ChatResponse(BaseModel):
    reply: str


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    try:
        reply = run_agent(
            message=req.message,
            groq_api_key=req.groq_api_key,
            model_name=req.model_name,
            usecase=req.usecase,
            tavily_api_key=req.tavily_api_key,
            thread_id=req.thread_id,
        )
        return ChatResponse(reply=reply)

    except ValueError as ve:
        logger.warning(f"Bad request: {ve}")
        raise HTTPException(status_code=400, detail=str(ve))

    except Exception as e:
        logger.exception("Unexpected server error")
        raise HTTPException(status_code=500, detail=f"Server Error: {str(e)}")