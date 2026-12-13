"""
Integration: a real MCP client talks to the real MCP server over stdio.
The server process uses the same offline test index as the other tests.
"""

import os
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from client.main import mcp_tools_to_ollama_format
from client.react import run_react


@pytest.fixture
def server_params():
    return StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=dict(os.environ))


async def test_initialize_list_and_call(server_params):
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            assert init.server_info.name == "rag-search-server"

            tools = (await session.list_tools()).tools
            assert {t.name for t in tools} == {"search", "list_documents", "get_document"}

            result = await session.call_tool("search", {"query": "can I bring a dog", "top_k": 3})
            assert not result.is_error
            assert "faq.txt" in result.content[0].text


async def test_react_agent_with_scripted_llm_against_real_server(server_params):
    """Scripted LLM decisions, but real MCP calls and real retrieval."""
    script = [
        {"content": "", "thinking": "", "tool_calls": [{"name": "search", "arguments": {"query": "dogs allowed terrace animals", "top_k": 2}}]},
        {"content": "", "thinking": "", "tool_calls": [{"name": "list_documents", "arguments": {}}]},
        {"content": "CONFIRMED: dogs on the terrace [faq.txt]\nNOT CONFIRMED: cats", "thinking": "", "tool_calls": []},
    ]

    def llm(messages, tools=None, think=None, format=None):
        if format is not None:
            return {"content": '{"questions": ["animals", "what documents exist"]}', "thinking": "", "tool_calls": []}
        return script.pop(0)

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = mcp_tools_to_ollama_format((await session.list_tools()).tools)

            async def call_tool(name, arguments):
                result = await session.call_tool(name, arguments)
                return result.content[0].text, result.is_error

            result = await run_react(llm, call_tool, tools, "q", log=lambda *a, **k: None)

    assert [t["action"] for t in result["trace"]] == ["tool_call", "tool_call", "final_answer"]
    assert "faq.txt" in result["trace"][0]["observation"]
    assert "story.txt" in result["trace"][1]["observation"]
    assert result["warnings"] == []
