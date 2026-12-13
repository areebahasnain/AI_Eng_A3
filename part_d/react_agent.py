"""
Part D: the ReAct agent, wired to Ollama (the LLM) and the MCP server (the tools).

The loop itself is in src/client/react.py. This file only connects the pieces
and runs the challenge question.

    uv run python part_d/react_agent.py            # asks for questions
    uv run python part_d/react_agent.py --challenge # runs the challenge request
"""

import asyncio
import subprocess
import sys

import ollama
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from client.main import mcp_tools_to_ollama_format, server_params
from client.react import MAX_ITERATIONS, run_react
from server.config import CONFIG

CHALLENGE = ("I'm planning to visit the cafe with my cat. Can I sit outside, what food options "
             "are available, and are there any allergy considerations I should know about?")


def ollama_llm(messages, tools=None, think=None, format=None) -> dict:
    """Adapter: one Ollama chat call -> the plain dict that run_react expects."""
    kwargs = {}
    if tools:
        kwargs["tools"] = tools
    if think is not None:
        kwargs["think"] = think
    if format is not None:
        kwargs["format"] = format
    msg = ollama.chat(model=CONFIG["ollama_model"], messages=messages, **kwargs).message
    return {
        "content": msg.content or "",
        "thinking": getattr(msg, "thinking", None) or "",
        "tool_calls": [{"name": c.function.name, "arguments": dict(c.function.arguments or {})}
                       for c in (msg.tool_calls or [])],
    }


def make_tool_caller(session: ClientSession):
    """Adapter: MCP session -> async (name, args) -> (text, is_error)."""
    async def call_tool(name: str, arguments: dict):
        result = await session.call_tool(name, arguments)
        text = "\n".join(c.text for c in result.content if getattr(c, "text", None))
        return text or "The tool returned no text.", bool(getattr(result, "is_error", False))
    return call_tool


def print_final(result: dict) -> None:
    print(f"\n{'=' * 64}\n[FINAL ANSWER] (stopped: {result['stopped']}, "
          f"tool calls: {sum(1 for t in result['trace'] if t['action'] == 'tool_call')})\n{'=' * 64}")
    print(result["answer"])
    for w in result["warnings"]:
        print(f"[grounding check] WARNING: {w}")


async def main() -> None:
    print("=== THE WANDERING KETTLE: REACT AGENT ===")
    print(f"LLM: {CONFIG['ollama_model']}   max iterations: {MAX_ITERATIONS}")

    async with stdio_client(server_params(), errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = mcp_tools_to_ollama_format((await session.list_tools()).tools)
            print(f"[TOOLS] {[t['function']['name'] for t in tools]}")
            call_tool = make_tool_caller(session)

            if "--challenge" in sys.argv:
                print(f"\nChallenge request:\n{CHALLENGE}")
                print_final(await run_react(ollama_llm, call_tool, tools, CHALLENGE))
                return

            print("Type 'quit' to exit.")
            while True:
                try:
                    question = input("\nQuestion: ").strip()
                except EOFError:
                    break
                if question.lower() == "quit":
                    break
                if question:
                    print_final(await run_react(ollama_llm, call_tool, tools, question))


if __name__ == "__main__":
    asyncio.run(main())
