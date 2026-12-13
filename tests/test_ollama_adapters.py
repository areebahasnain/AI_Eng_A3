"""
The Ollama wiring (Part C client and Part D adapter), tested end to end with
ollama.chat replaced by a stub that returns the REAL ollama response types.
The MCP server and retrieval are real. Only the model's words are scripted.
"""

import os
import sys
from pathlib import Path

import ollama
import pytest
from mcp import ClientSession
from mcp.client.stdio import stdio_client
from mcp.client.stdio import StdioServerParameters

sys.path.insert(0, str(Path(__file__).parent.parent / "part_d"))

import react_agent  # noqa: E402
from client import main as client_main  # noqa: E402
from client.react import run_react  # noqa: E402


def tool_reply(name, **args):
    call = ollama.Message.ToolCall(function=ollama.Message.ToolCall.Function(name=name, arguments=args))
    return ollama.ChatResponse(message=ollama.Message(role="assistant", content="", tool_calls=[call]))


def text_reply(text, thinking=None):
    return ollama.ChatResponse(message=ollama.Message(role="assistant", content=text, thinking=thinking))


@pytest.fixture
def params():
    return StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=dict(os.environ))


async def test_part_c_flow(monkeypatch, params):
    replies = [
        tool_reply("search", query="friday closing time", top_k=3),   # decision call
        text_reply("Friday closing time is 22:00 [hours_access.txt]"),  # answer call
    ]
    seen = []

    def fake_chat(**kwargs):
        seen.append(kwargs)
        return replies.pop(0)

    monkeypatch.setattr(ollama, "chat", fake_chat)

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = client_main.mcp_tools_to_ollama_format((await session.list_tools()).tools)
            out = await client_main.answer_question(session, tools, "When do you close on Friday?")

    assert out["tool"] == "search" and out["arguments"]["query"] == "friday closing time"
    assert "source:" in out["observation"]
    assert out["answer"].startswith("Friday closing time")
    assert out["warnings"] == [] or "never retrieved" in out["warnings"][0]  # citation check ran
    assert seen[0]["tools"] and seen[1]["think"] is False
    assert "ONLY the reference passages" in seen[1]["messages"][0]["content"]


async def test_part_c_llm_answers_without_tool_is_flagged(monkeypatch, params):
    monkeypatch.setattr(ollama, "chat", lambda **kw: text_reply("Sure, we have EV charging!"))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = client_main.mcp_tools_to_ollama_format((await session.list_tools()).tools)
            out = await client_main.answer_question(session, tools, "EV charging?")
    assert "not grounded" in out["warnings"][0]


async def test_part_d_adapter_and_loop_with_real_ollama_types(monkeypatch, params):
    replies = [
        text_reply('{"questions": ["animals", "food"]}'),                          # plan
        tool_reply("search", query="animals allowed", top_k=2),
        tool_reply("search", query="food menu", top_k="2"),                        # top_k as string: coerced
        text_reply("CONFIRMED: terrace for dogs [faq.txt]", thinking="enough evidence"),
    ]
    seen = []

    def fake_chat(**kwargs):
        seen.append(kwargs)
        return replies.pop(0)

    monkeypatch.setattr(ollama, "chat", fake_chat)

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = client_main.mcp_tools_to_ollama_format((await session.list_tools()).tools)
            result = await run_react(react_agent.ollama_llm, react_agent.make_tool_caller(session),
                                     tools, "q", log=lambda *a, **k: None)

    assert [t["action"] for t in result["trace"]] == ["tool_call", "tool_call", "final_answer"]
    assert seen[0]["think"] is False and "format" in seen[0]      # plan call
    assert "tools" in seen[1] and seen[1]["messages"][0]["role"] == "system"
    # the history sent on the last call contains both tool results, as Ollama-style tool messages
    last = seen[-1]["messages"]
    assert [m["role"] for m in last].count("tool") == 2
    assert all(m.get("tool_name") == "search" for m in last if m["role"] == "tool")
