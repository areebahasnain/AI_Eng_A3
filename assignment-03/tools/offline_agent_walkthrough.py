"""Walk through the real ReAct controller with deterministic mock Ollama/MCP.

This illustrates loop and history mechanics only. It is not a live LLM,
ChromaDB, or MCP-protocol run and must not be reported as one.
"""

from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from client.agent import run_agent  # noqa: E402


def tool_call(name: str, arguments: dict):
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


DECISIONS = [
    tool_call("list_documents", {}),
    tool_call("search", {"query": "cat visiting policy", "top_k": 5}),
    tool_call("search", {"query": "plant-based food and cross-contact", "top_k": 5}),
]


def fake_chat(**kwargs):
    tool_messages = sum(message.get("role") == "tool" for message in kwargs["messages"])
    if tool_messages < len(DECISIONS):
        assistant = SimpleNamespace(content="", tool_calls=[DECISIONS[tool_messages]])
    else:
        assistant = SimpleNamespace(
            content=(
                "Confirmed: faq.txt says dogs may use the small terrace and assistance "
                "animals are welcome anywhere; the documents do not specify a cat policy. "
                "menu_food.txt lists the roasted vegetable and hummus sandwich ($5.60), "
                "rice porridge ($5.00), and mushroom toast ($6.60). allergens.txt says "
                "the sandwich and rice porridge contain no dairy; mushroom toast can be "
                "plant-based without butter. The kitchen cannot guarantee food is free "
                "from traces, so confirm serious allergies with staff."
            ),
            tool_calls=[],
        )
    return SimpleNamespace(message=assistant)


sys.modules["ollama"] = types.SimpleNamespace(chat=fake_chat)


class OfflineSession:
    async def call_tool(self, name: str, arguments: dict):
        if name == "list_documents":
            result = "\n".join(sorted(
                path.name for path in (ROOT / "data/documents").glob("*.txt")
            ))
        elif name == "search" and "cat" in arguments["query"].lower():
            result = (
                "[1] source: faq.txt, passage 2/2 (distance: 0.30)\n"
                "Dogs are welcome on the small terrace but not inside. Assistance animals "
                "are welcome anywhere. The cafe documents do not specify a cat policy."
            )
        else:
            result = (
                "[1] source: allergens.txt (distance: 0.24)\n"
                "Roasted vegetable sandwich and rice porridge contain no dairy. Mushroom "
                "toast is plant-based without butter. One preparation surface; the cafe "
                "cannot promise items are free from traces.\n\n"
                "[2] source: menu_food.txt (distance: 0.29)\n"
                "Roasted vegetable and hummus $5.60; rice porridge $5.00; mushroom toast $6.60."
            )
        return SimpleNamespace(content=[SimpleNamespace(text=result)], isError=False)


class Tool:
    def __init__(self, name, description, input_schema):
        self.name = name
        self.description = description
        self.input_schema = input_schema


TOOLS = [
    Tool("search", "Search cafe passages", {
        "type": "object",
        "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
        "required": ["query"],
    }),
    Tool("list_documents", "List source files", {"type": "object", "properties": {}}),
    Tool("get_document", "Read one source", {
        "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
    }),
]


def show(event: dict):
    if event["type"] == "decision":
        print(f"\n[OFFLINE AGENT DECISION {event['step']}] {event['message']}")
    elif event["type"] == "tool_call":
        print(f"[MOCK MCP CALL] {event['name']}({event['arguments']})")
    elif event["type"] == "tool_result":
        print(f"[MOCK TOOL RESULT: {event['name']}]\n{event['result']}\n")


async def main():
    print("=" * 74)
    print("OFFLINE AGENT LOOP WALKTHROUGH - SCRIPTED MODEL + MOCK MCP RESULTS")
    print("Not a live Ollama, ChromaDB, or MCP protocol run.")
    print("The Python ReAct controller itself is the project implementation.")
    print("=" * 74)
    question = "I plan to visit with my cat. What food can I get, and what dietary issues matter?"
    print(f"\nQuestion: {question}")
    answer = await run_agent(question, OfflineSession(), TOOLS, max_steps=5, on_event=show)
    print("\n[Scripted final response from the mock model]")
    print(answer)
    print("\n" + "=" * 74)
    print("END OFFLINE WALKTHROUGH - verify live behavior after installing dependencies")


if __name__ == "__main__":
    asyncio.run(main())
