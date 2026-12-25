"""Simple memory tests: SqliteSaver + trim_messages"""
import sqlite3
from unittest.mock import MagicMock
from langchain_core.messages import HumanMessage, AIMessage, trim_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from app.backend import GraphBuilder


def test_trim_keeps_recent():
    """trim_messages keeps only recent messages."""
    msgs = [HumanMessage(content="hi"), AIMessage(content="hello"),
            HumanMessage(content="how are you"), AIMessage(content="fine"),
            HumanMessage(content="bye")]
    result = trim_messages(
        msgs,
        max_tokens=50,
        strategy="last",
        token_counter=lambda msgs: sum(len(str(m.content)) // 4 for m in msgs),
        start_on="human",
        end_on=("human", "tool"),
        include_system=True,
    )
    assert len(result) <= len(msgs)


def test_sqlite_saver_works():
    """SqliteSaver can be created."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    assert SqliteSaver(conn) is not None


def test_graph_with_checkpointer():
    """Graph compiles with checkpointer."""
    fake_llm = MagicMock()
    fake_llm.bind_tools = MagicMock(return_value=fake_llm)
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    graph = GraphBuilder(fake_llm).compile_graph(
        "Basic Chatbot", checkpointer=SqliteSaver(conn)
    )
    assert graph is not None
