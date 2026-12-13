"""
The MCP client (Part C): one-shot RAG.

    question -> LLM picks a tool -> Python calls it over MCP
             -> passages come back -> LLM writes the answer from them

The LLM never runs anything. It only asks for a tool; this file makes the call.

Usage:
    uv run python -m client.main
"""

import asyncio
import json
import os
import subprocess

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from client.grounding import NOT_SPECIFIED, check_grounding
from server.config import CONFIG

DEBUG = os.environ.get("RAG_DEBUG", "").lower() in ("1", "true", "yes")

ANSWER_PROMPT = f"""You are the assistant for a cafe called The Wandering Kettle.
Answer the question using ONLY the reference passages below.

Rules:
- If the passages do not contain the answer, reply exactly: "{NOT_SPECIFIED}"
- Never use outside knowledge and never guess. A rule about one thing does not
  automatically apply to a different thing unless a passage says so.
- If a passage warns about traces, cross-contact or uncertainty, repeat the warning.
- After each fact write the source file in square brackets, like [faq.txt].

[Reference]
{{context}}

[Question]
{{question}}

[Answer]"""


def debug_jsonrpc(direction: str, method: str, data: dict) -> None:
    """Print the JSON-RPC traffic (RAG_DEBUG=1 only)."""
    if DEBUG:
        text = json.dumps(data, indent=2, ensure_ascii=False)
        print(f"\n[JSON-RPC] {direction}: {method}\n{text[:1200]}\n")


def mcp_tools_to_ollama_format(mcp_tools: list) -> list[dict]:
    """
    Convert MCP tool definitions into Ollama's function format.

    MCP:    Tool(name, description, input_schema)
    Ollama: {"type": "function", "function": {"name", "description", "parameters"}}
    """
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            },
        }
        for tool in mcp_tools
    ]


def call_llm(message: str, tools: list[dict]):
    """Ask Ollama which tool to call, if any. Thinking stays on: it picks tools better."""
    import ollama
    return ollama.chat(
        model=CONFIG["ollama_model"],
        messages=[{"role": "user", "content": message}],
        tools=tools,
    )


def generate_answer(context: str, question: str) -> str:
    """Ask Ollama to answer from the retrieved passages only."""
    import ollama
    prompt = ANSWER_PROMPT.format(context=context, question=question)
    response = ollama.chat(
        model=CONFIG["ollama_model"],
        messages=[{"role": "user", "content": prompt}],
        think=False,  # only prose to write, no decision to make
    )
    return response.message.content.strip()


async def answer_question(session: ClientSession, tools: list[dict], question: str) -> dict:
    """Run the whole Part C flow for one question and return what happened."""
    out = {"question": question, "tool": None, "arguments": None, "observation": "", "answer": "", "warnings": []}

    print("  [1] question + tool definitions -> LLM")
    response = call_llm(question, tools)
    tool_calls = response.message.tool_calls

    if not tool_calls:
        # The LLM answered without looking anything up: nothing to ground it on.
        out["answer"] = (response.message.content or "").strip()
        out["warnings"] = ["the LLM answered without calling a tool, so the answer is not grounded"]
        return out

    call = tool_calls[0]
    out["tool"], out["arguments"] = call.function.name, dict(call.function.arguments)
    print(f"  [2] LLM chose tool: {out['tool']}({out['arguments']})")

    debug_jsonrpc("-> sent", "tools/call", {"method": "tools/call", "params": {"name": out["tool"], "arguments": out["arguments"]}})
    result = await session.call_tool(out["tool"], out["arguments"])
    out["observation"] = "\n".join(c.text for c in result.content if getattr(c, "text", None))
    debug_jsonrpc("<- received", "tools/call", {"content": out["observation"]})
    print(f"  [3] MCP tool returned {len(out['observation'])} characters")

    print("  [4] question + retrieved passages -> LLM")
    out["answer"] = generate_answer(out["observation"], question)
    out["warnings"] = check_grounding(out["answer"], out["observation"])
    return out


def print_result(out: dict) -> None:
    print("\n[Answer]")
    print(out["answer"])
    for w in out["warnings"]:
        print(f"[grounding check] WARNING: {w}")
    print()


def server_params() -> StdioServerParameters:
    return StdioServerParameters(command="uv", args=["run", "python", "-m", "server.main"], env=dict(os.environ))


async def run_client() -> None:
    print("=== MCP RAG client ===")
    print(f"LLM: {CONFIG['ollama_model']}   (type 'quit' to leave)\n")

    async with stdio_client(server_params(), errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            print(f"[connected] server: {init.server_info.name}")
            tools = (await session.list_tools()).tools
            print(f"[tools] {[t.name for t in tools]}\n")
            ollama_tools = mcp_tools_to_ollama_format(tools)

            while True:
                try:
                    question = input("Question: ").strip()
                except EOFError:
                    break
                if not question:
                    continue
                if question.lower() == "quit":
                    print("Bye.")
                    break
                print_result(await answer_question(session, ollama_tools, question))


def main() -> None:
    asyncio.run(run_client())


if __name__ == "__main__":
    main()
