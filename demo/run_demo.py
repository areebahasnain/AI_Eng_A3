"""
Demo runner: walks through all four parts in the order of the assignment.

Start your screen recorder, then run:

    uv run python demo/run_demo.py              # pauses between steps, so you can talk
    uv run python demo/run_demo.py --part D     # only one part (A, B, C or D)
    uv run python demo/run_demo.py --no-pause   # no pauses (used to capture logs)

Each step prints a "SAY:" box with the points to explain (numbers refer to the
assignment). Everything else on screen is real output from the real code.
"""

import argparse
import asyncio
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "part_d"))  # so react_agent can be imported

from mcp import ClientSession  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

from client.main import answer_question, mcp_tools_to_ollama_format, print_result, server_params  # noqa: E402
from client.react import run_react  # noqa: E402
from react_agent import CHALLENGE, make_tool_caller, ollama_llm, print_final  # noqa: E402

PAUSE = True

PART_C_QUESTIONS = [
    "What time do you close on Friday?",
    "Can I get an oat milk latte, and does it cost extra?",
    "What sandwiches do you have and how much are they?",
    "I have a severe nut allergy. Is it safe to eat a pastry?",
    "Can I bring my dog to the cafe?",
]
PART_C_MISSING = "Do you have an EV charging station for electric cars?"
PART_D_SIMPLE = "What time does the cafe open on Saturday?"


def banner(title: str) -> None:
    print("\n" + "#" * 72 + f"\n# {title}\n" + "#" * 72)


def say(*points: str) -> None:
    print("\n  +-- SAY " + "-" * 61)
    for p in points:
        for line in textwrap.wrap(p, 66):
            print(f"  | {line}")
    print("  +" + "-" * 69)


def pause() -> None:
    if PAUSE:
        input("\n[Enter to continue] ")


def run_script(*args: str) -> None:
    subprocess.run([sys.executable, *args], cwd=ROOT, check=False)


# ---------------------------------------------------------------- Part A
def part_a() -> None:
    banner("PART A - Build and understand the RAG pipeline")
    say("(1,2) Source files are loaded from data/documents, embedded by multilingual-e5-small "
        "into 384-number vectors, stored in ChromaDB, and a question is embedded the same way "
        "and matched to the nearest vectors.",
        "(4) Embedding model = text to meaning vector. Vector DB = stores vectors, finds nearest ones. "
        "Similarity search = cosine distance, smaller is closer. top-K = how many nearest results we keep.")
    pause()
    print("\n$ steps/01_chromadb.py  (the starter's vector database example)")
    run_script("steps/01_chromadb.py")
    pause()
    banner("PART A - five test questions, baseline vs chunked (item 3 and 5)")
    say("(3) For each question: which text was retrieved, and was it relevant? The script knows the "
        "right file and section, so it reports the rank of the correct result.",
        "(4) Semantic example at the end: the question says 'warm' and 'freezing' but the menu text "
        "contains neither word, and the drinks menu is still found.",
        "(5) Improvement = chunk by section, keep title and heading in the text, add metadata. "
        "Compare the two tables honestly, including questions where chunking did not help.")
    run_script("part_a/compare_retrieval.py")
    pause()


# ---------------------------------------------------------------- Part B
def part_b() -> None:
    banner("PART B - MCP: raw JSON-RPC, then the SDK")
    say("(6,7) Watch the four messages: initialize (version + capabilities), notifications/initialized "
        "(no id, so no reply), tools/list (discover tools + input schemas), tools/call (run one tool).",
        "tools/list lets any client learn the tools without hard-coding. tools/call runs one by name.")
    pause()
    run_script("steps/02_mcp_raw.py")
    pause()
    say("(8,9) Same exchange with the SDK. Server = src/server/main.py. Client = this script. "
        "Tools = search, list_documents, get_document.",
        "(10) Trace one call: client call_tool -> JSON-RPC tools/call over stdin -> server search() "
        "-> ChromaDB query -> text result over stdout -> client.",
        "(11) MCP only standardises discovery and invocation. The searching is ChromaDB's job.")
    run_script("steps/03_mcp_sdk.py")
    pause()


# ---------------------------------------------------------------- Part C
async def part_c() -> None:
    banner("PART C - LLM + RAG")
    say("(14) The sequence for every question: user question -> LLM chooses a tool -> Python calls it "
        "through MCP -> passages come back -> LLM writes the answer from them.",
        "(13) Five questions on different topics: hours, drinks, food, allergies, animals.")
    pause()
    async with stdio_client(server_params(), errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = mcp_tools_to_ollama_format((await session.list_tools()).tools)

            for q in PART_C_QUESTIONS:
                print(f"\nQuestion: {q}")
                print_result(await answer_question(session, tools, q))

            banner("PART C - a question the documents cannot answer (item 15)")
            say("(15) EV charging is not in any document. The right answer is that the documents do not "
                "specify it. If the model invents one, point at the safeguards: the answer prompt "
                "('say it is not specified'), the citation rule, and the grounding check in Python.")
            print(f"\nQuestion: {PART_C_MISSING}")
            print_result(await answer_question(session, tools, PART_C_MISSING))
    pause()


# ---------------------------------------------------------------- Part D
def trace_table(result: dict) -> None:
    print("\nTRACE SUMMARY")
    print(f"{'iter':<5}{'action':<16}{'tool':<16}arguments")
    for t in result["trace"]:
        print(f"{t['iteration']:<5}{t['action']:<16}{str(t['tool'] or '-'):<16}{t['arguments'] or ''}")


async def part_d() -> None:
    banner("PART D - ReAct agent")
    say("(16-19) The loop is plain Python in src/client/react.py. Each iteration: the LLM REASONS and "
        "picks an action, Python ACTS (validates and runs ONE MCP tool call), the result is an "
        "OBSERVATION appended to the history. Max 6 iterations; bad tool names, bad arguments and "
        "tool errors are sent back to the LLM as observations.",
        "(20) Final answer format: CONFIRMED / NOT CONFIRMED / WARNINGS, checked against what was retrieved.",
        "One-shot vs ReAct: one-shot = one retrieval, one answer. ReAct = the LLM sees each result and "
        "can ask for another tool call before answering.")
    pause()
    async with stdio_client(server_params(), errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = mcp_tools_to_ollama_format((await session.list_tools()).tools)
            call_tool = make_tool_caller(session)

            print(f"\nChallenge request:\n{CHALLENGE}")
            result = await run_react(ollama_llm, call_tool, tools, CHALLENGE)
            print_final(result)
            trace_table(result)
            say("Point at the trace: each row is LLM decision -> tool + arguments -> observation -> next decision. "
                "This request needs several tool calls (animals, food, allergies).")
            pause()

            banner("PART D - a question that needs only one tool call")
            say("Here the agent stops and answers after one observation: no more evidence is needed.")
            print(f"\nQuestion: {PART_D_SIMPLE}")
            result = await run_react(ollama_llm, call_tool, tools, PART_D_SIMPLE)
            print_final(result)
            trace_table(result)
            say("Limitation to state: the 1.7B model can still misread a retrieved passage when it writes the "
                "answer (for example mixing up which dish contains butter). Fix: the grounding check plus a "
                "verification pass, a larger model, or quoting the exact sentence for each claim.")
    pause()


def main() -> None:
    global PAUSE
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=list("ABCD"), help="run one part only")
    parser.add_argument("--no-pause", action="store_true")
    args = parser.parse_args()
    PAUSE = not args.no_pause

    if args.part in (None, "A"):
        part_a()
    if args.part in (None, "B"):
        part_b()
    if args.part in (None, "C"):
        asyncio.run(part_c())
    if args.part in (None, "D"):
        asyncio.run(part_d())
    banner("END OF DEMO")


if __name__ == "__main__":
    main()
