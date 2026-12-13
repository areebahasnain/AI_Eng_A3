"""
Part D: Iterative ReAct Agent
Uses Ollama for decisions and MCP tools for retrieval.
"""

import asyncio
import json
import os
import subprocess

import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from server.config import CONFIG


MAX_ITERATIONS = 6


def mcp_tools_to_ollama_format(mcp_tools):
    """Convert MCP tool definitions into Ollama function definitions."""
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


def normalize_arguments(arguments):
    """Ensure tool arguments are a dictionary."""
    if isinstance(arguments, dict):
        return arguments

    if isinstance(arguments, str):
        parsed = json.loads(arguments)
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("Tool arguments must be a JSON object.")


async def run_agent(session, tools, question):
    """Run the iterative Thought/Action/Observation cycle."""

    messages = [
        {
            "role": "system",
            "content": (
                "You are a careful knowledge assistant for The Wandering Kettle cafe. "
                "Use the available tools to retrieve evidence before answering. "
                "Make only ONE tool call per iteration. Use additional iterations "
                "when more information is needed. Base every claim on retrieved evidence. "
                "Never infer that a policy for one animal applies to another: "
                "the dog policy does not confirm the cat policy. Say cat access "
                "is unconfirmed if no source explicitly mentions cats. "
                "Never call food allergy-safe when the source warns about cross-contact "
                "or cannot guarantee the absence of traces. Clearly explain such warnings. "
                "Do not invent facts, prices, opening hours, or approximate values. "
                "Do not introduce unrelated information. "
                "Banana bread and lemon poppy seed cake contain butter, "
                "so never describe them as dairy-free or fully plant-based. "
                "The roasted vegetable and hummus sandwich and rice porridge "
                "contain no dairy. For severe nut allergies, never guarantee "
                "that pastry-case items are free from traces. "
                "Separate confirmed facts from missing information. "
                "For a question about visiting with an animal, food options, "
                "and allergies, you MUST make three separate search tool calls "
                "before giving the final answer: first search animal access, "
                "then search the food menu, then search allergy and dietary notes. "
                "Use exactly one tool call per iteration. Do not finish early "
                "until evidence for all three topics has been retrieved."
            ),
        },
        {"role": "user", "content": question},
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n{'=' * 60}")
        print(f"ITERATION {iteration}/{MAX_ITERATIONS}")
        print("=" * 60)

        try:
            response = ollama.chat(
                model=CONFIG["ollama_model"],
                messages=messages,
                tools=tools,
            )
        except Exception as error:
            print(f"[ERROR] Ollama request failed: {error}")
            return

        assistant_message = response.get("message", {})
        tool_calls = assistant_message.get("tool_calls", [])

        # No tool call means the LLM has produced its final answer.
        if not tool_calls:
            answer = assistant_message.get("content", "")
            print("\n[FINAL ANSWER]")
            print(answer or "The assistant did not provide an answer.")
            return

        # Preserve only the first tool call so each iteration performs
        # exactly one action and receives one observation.
        messages.append({
            "role": "assistant",
            "content": assistant_message.get("content", ""),
            "tool_calls": [tool_calls[0]],
        })

        # Execute one tool call per iteration.
        for tool_call in tool_calls[:1]:
            function = tool_call.get("function", {})
            tool_name = function.get("name", "")
            raw_arguments = function.get("arguments", {})

            print(f"\n[ACTION] Requested tool: {tool_name}")

            try:
                arguments = normalize_arguments(raw_arguments)
                print(f"[ACTION] Arguments: {arguments}")

                available_names = {tool["function"]["name"] for tool in tools}
                if tool_name not in available_names:
                    raise ValueError(f"Unknown tool: {tool_name}")

                result = await session.call_tool(tool_name, arguments)

                observation = "\n".join(
                    item.text
                    for item in result.content
                    if getattr(item, "text", None)
                )

                if getattr(result, "isError", False):
                    observation = f"Tool returned an error: {observation}"

                if not observation:
                    observation = "The tool returned no text content."

            except (ValueError, TypeError, json.JSONDecodeError) as error:
                observation = f"Tool call could not be processed: {error}"
            except Exception as error:
                observation = f"Tool execution failed: {error}"

            print("\n[OBSERVATION]")
            print(observation[:1500])
            if len(observation) > 1500:
                print("... [observation shortened in terminal]")

            # Give the tool result back to the LLM.
            messages.append({
                "role": "tool",
                "content": observation,
            })

    # Ask for a final response after the iteration limit.
    print("\n[NOTICE] Maximum iterations reached.")
    messages.append({
        "role": "user",
        "content": (
            "You have reached the tool-call limit. Give the best answer possible "
            "using only the evidence already retrieved. Clearly state anything "
            "that remains unconfirmed."
        ),
    })

    try:
        response = ollama.chat(
            model=CONFIG["ollama_model"],
            messages=messages,
            think=False,
        )
        print("\n[FINAL ANSWER]")
        print(response["message"]["content"])
    except Exception as error:
        print(f"[ERROR] Could not generate final answer: {error}")


async def main():
    server_params = StdioServerParameters(
        command="uv",
        args=["run", "python", "-m", "server.main"],
        env=dict(os.environ),
    )

    print("=== THE WANDERING KETTLE: REACT AGENT ===")
    print(f"LLM: {CONFIG['ollama_model']}")
    print(f"Maximum iterations: {MAX_ITERATIONS}")
    print("Type 'quit' to exit.\n")

    async with stdio_client(
        server_params,
        errlog=subprocess.DEVNULL,
    ) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools_result = await session.list_tools()
            mcp_tools = tools_result.tools
            ollama_tools = mcp_tools_to_ollama_format(mcp_tools)

            print("[CONNECTED] MCP server ready.")
            print("[TOOLS]", [tool.name for tool in mcp_tools])

            while True:
                try:
                    question = input("\nQuestion: ").strip()
                except EOFError:
                    break

                if question.lower() == "quit":
                    print("Goodbye.")
                    break

                if not question:
                    continue

                await run_agent(session, ollama_tools, question)


if __name__ == "__main__":
    asyncio.run(main())
