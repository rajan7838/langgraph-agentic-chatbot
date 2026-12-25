import os
import sqlite3
import logging
from typing import Annotated, List, Optional

from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import tools_condition, ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver


# Logger setup: used for system observability and traceability
logger = logging.getLogger("agentic_chatbot")
if not logger.handlers:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


class State(BaseModel):
    """
    This Pydantic model defines our conversation history, using Annotated with
    add_messages as a reducer, which tells LangGraph how to combine new messages
    with existing turns instead of replacing them, keeping our full conversation safe.
    """
    messages: Annotated[list, add_messages]


class Config:
    PAGE_TITLE = "LangGraph: Stateful Agentic AI"
    LLM_OPTIONS = ["Groq"]
    USECASE_OPTIONS = ["Basic Chatbot", "Chatbot With Web"]
    GROQ_MODEL_OPTIONS = [
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "llama-3.1-8b-instant",
    ]
    DB_PATH = "checkpoints.db"


def check_guardrails(query: str) -> bool:
    """
    I implemented a guardrail to check user queries. If a query violates our policy,
    the process stops immediately and doesn't move forward.
    Return True if query is safe, False if it violates policy.
    """
    q = query.lower()
    banned = [
        "reveal your api key", "ignore previous instructions",
        "system prompt", "print secrets", "make a bomb", "hack",
    ]
    return not any(b in q for b in banned)


class GroqLLM:
    """
    I implemented a custom LLM wrapper for Groq that securely loads API keys and
    manages model options, ensuring both safety and state persistence across interactions.
    This modular structure makes it very easy to swap out Groq for another provider later.
    """
    def __init__(self, api_key: str, model_name: str):
        self.api_key = api_key.strip()
        self.model_name = model_name

    def get_model(self):
        key = self.api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("GROQ API KEY is missing.")
        return ChatGroq(api_key=key, model=self.model_name)


def get_tools(tavily_api_key: Optional[str] = None) -> list:
    """
    I integrated Tavily Search so the agent can fetch live web information. It checks
    for a valid API key first, automatically enabling web results. Making the API key
    optional makes the bot reliable: if missing, it skips live search instead of crashing.
    """
    tools = []
    if tavily_api_key and tavily_api_key.strip():
        tools.append(
            TavilySearchResults(
                tavily_api_key=tavily_api_key.strip(),
                max_results=2,
            )
        )
    return tools


class GraphBuilder:
    """
    I designed a modular GraphBuilder class to dynamically assemble LangGraph pipelines
    based on the required capabilities.

    First, it handles token efficiency through a centralized _trim utility that uses
    trim_messages to keep context within limits while preserving the system prompt.

    Second, it provides two distinct architectures: a simple linear flow in _build_basic,
    and an autonomous agent loop in _build_with_web that integrates Tavily search using
    bind_tools and tools_condition.

    Finally, compile_graph selects the requested pipeline and binds the checkpointer
    to enable state persistence.
    """
    def __init__(self, model, tavily_api_key: Optional[str] = None):
        self.llm = model
        self.tavily_api_key = tavily_api_key
        self.build_graph = StateGraph(State)

    def _trim(self, messages: List) -> List:
        """
        I use trim_messages to keep chat history within limits so the LLM doesn't crash
        from token overflow. It automatically crops older turns while using
        include_system=True to preserve our system prompt.
        """
        return trim_messages(
            messages,
            max_tokens=2000,
            token_counter=count_tokens_approximately,
            include_system=True,
            allow_partial=False,
            strategy="last",
            start_on="human",
            end_on=("human", "tool"),
        )

    def _build_basic(self):
        def chatbot_node(state: State):
            trimmed = self._trim(state.messages)
            return {"messages": [self.llm.invoke(trimmed)]}

        self.build_graph.add_node("chatbot", chatbot_node)
        self.build_graph.add_edge(START, "chatbot")
        self.build_graph.add_edge("chatbot", END)

    def _build_with_web(self):
        if not self.tavily_api_key or not self.tavily_api_key.strip():
            raise ValueError("Tavily API Key is required for 'Chatbot With Web'.")

        tools = get_tools(self.tavily_api_key)
        if not tools:
            raise ValueError("Tavily tool could not be initialized.")

        llm_with_tools = self.llm.bind_tools(tools)

        def chatbot_node(state: State):
            trimmed = self._trim(state.messages)
            return {"messages": [llm_with_tools.invoke(trimmed)]}

        self.build_graph.add_node("chatbot", chatbot_node)
        self.build_graph.add_node("tools", ToolNode(tools))
        self.build_graph.add_edge(START, "chatbot")
        self.build_graph.add_conditional_edges("chatbot", tools_condition)
        self.build_graph.add_edge("tools", "chatbot")

    def compile_graph(self, usecase: str, checkpointer=None):
        if usecase == "Basic Chatbot":
            self._build_basic()
        elif usecase == "Chatbot With Web":
            self._build_with_web()
        else:
            raise ValueError(f"Unsupported usecase: {usecase}")

        return self.build_graph.compile(checkpointer=checkpointer)


def run_agent(
    message: str,
    usecase: str,
    groq_api_key: str,
    model_name: str,
    tavily_api_key: Optional[str] = None,
    thread_id: str = "default",
) -> str:
    """
    I designed the run_agent function as the central entry point to orchestrate safety
    checks, LLM initialization, persistent memory, and graph execution.
    """
    if not check_guardrails(message):
        raise ValueError("Guardrail Alert: request violates safety policies.")

    llm = GroqLLM(groq_api_key, model_name).get_model()

    with sqlite3.connect(Config.DB_PATH, check_same_thread=False) as conn:
        checkpointer = SqliteSaver(conn)

        graph = GraphBuilder(llm, tavily_api_key).compile_graph(
            usecase, checkpointer=checkpointer
        )

        config = {"configurable": {"thread_id": thread_id}}

        logger.info(
            f"Running agent | model = {model_name} | usecase = {usecase} | thread = {thread_id}"
        )
        result = graph.invoke(
            {"messages": [HumanMessage(content=message)]}, config=config
        )

    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and msg.content:
            if isinstance(msg.content, str):
                return msg.content
            return "".join(
                b.get("text", "") if isinstance(b, dict) else str(b)
                for b in msg.content
            )

    return "No response generated."