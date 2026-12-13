"""
Part D: the iterative ReAct loop, written out explicitly (no agent framework).

    plan      LLM splits the request into the pieces of information it needs
    loop      REASON  the LLM looks at the history and picks an action
              ACT     PYTHON (not the LLM) validates and executes the MCP tool
              OBSERVE the tool result is appended to the history
              ...repeat until the LLM gives a final answer or the limit is hit
    check     the answer is checked against what was actually retrieved

The loop does not know about Ollama or MCP. It receives two functions:

    llm(messages, tools=None, think=None, format=None) -> {"content", "thinking", "tool_calls": [{"name", "arguments"}]}
    call_tool(name, arguments)                         -> (text, is_error)

so tests can drive it with a scripted LLM and a fake tool.
"""

import json

from client.grounding import check_grounding

MAX_ITERATIONS = 6
MAX_PUSHBACKS = 2   # how often an early final answer may be rejected
MAX_PLAN_ITEMS = 4

SYSTEM_PROMPT = """You are the assistant for a cafe called The Wandering Kettle.
You answer ONLY from evidence that you retrieve with the tools.

How to work:
- Think about what is still unknown, call ONE tool, read the result, then decide
  whether another call is needed.
- Search one topic per call with a short, specific query.
- A request with several parts needs a separate search for each part.
- Give the final answer only when every part has evidence, or a search showed
  that the documents are silent about it.

Final answer format:
CONFIRMED: facts the documents state, each followed by its source file, like [faq.txt].
NOT CONFIRMED: parts the documents do not cover. Say they are not specified.
WARNINGS: allergy or safety cautions, repeated from the documents.

Rules:
- Never guess prices, hours, ingredients or policies.
- A rule about one thing (one animal, one dish) does not apply to a similar
  thing unless a document says so.
- Never call a food safe or free of an ingredient if the documents warn about
  traces or cross-contact."""

PLAN_PROMPT = (
    "Split the user's request into the separate pieces of information needed to answer it. "
    'Reply with JSON only: {"questions": ["...", "..."]} with 1 to 4 short items. Do not answer them.'
)
PLAN_FORMAT = {
    "type": "object",
    "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
    "required": ["questions"],
}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

class ToolCallError(Exception):
    """The LLM asked for something invalid. The message is shown back to the LLM."""


def validate_tool_call(name: str, arguments, tools: list[dict]) -> dict:
    """Check tool name and arguments against the MCP schema. Returns clean arguments."""
    by_name = {t["function"]["name"]: t["function"] for t in tools}
    if name not in by_name:
        raise ToolCallError(f"Unknown tool '{name}'. Available tools: {', '.join(by_name)}.")

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as e:
            raise ToolCallError(f"Arguments are not valid JSON ({e}). Send a JSON object.")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise ToolCallError("Arguments must be a JSON object of name/value pairs.")

    schema = by_name[name].get("parameters") or {}
    props = schema.get("properties", {})
    for key in arguments:
        if key not in props:
            raise ToolCallError(f"Tool '{name}' has no argument '{key}'. Allowed: {list(props) or 'none'}.")
    for key in schema.get("required", []):
        if key not in arguments:
            raise ToolCallError(f"Tool '{name}' needs the argument '{key}'.")

    clean = {}
    for key, value in arguments.items():
        kind = props[key].get("type")
        if kind == "integer":
            try:
                value = int(value)
            except (TypeError, ValueError):
                raise ToolCallError(f"Argument '{key}' must be an integer, got {value!r}.")
        elif kind == "string" and not isinstance(value, str):
            raise ToolCallError(f"Argument '{key}' must be a string, got {value!r}.")
        clean[key] = value
    return clean


def make_plan(llm, question: str) -> list[str]:
    """Ask the LLM which pieces of information the request needs. Falls back to the question itself."""
    try:
        reply = llm(
            [{"role": "system", "content": PLAN_PROMPT}, {"role": "user", "content": question}],
            think=False,
            format=PLAN_FORMAT,
        )
        items = json.loads(reply["content"])["questions"]
        items = [str(i).strip() for i in items if str(i).strip()][:MAX_PLAN_ITEMS]
        return items or [question]
    except Exception:
        return [question]


def short(text: str, limit: int = 500) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit] + f" ... [{len(text)} chars in total]"


# ----------------------------------------------------------------------------
# The loop
# ----------------------------------------------------------------------------

async def run_react(llm, call_tool, tools: list[dict], question: str,
                    max_iterations: int = MAX_ITERATIONS, log=print) -> dict:
    """Run the agent on one question. Returns {"answer", "trace", "warnings", "stopped"}."""
    trace = []
    observations = []
    seen_calls = set()
    good_calls = 0
    pushbacks = 0

    plan = make_plan(llm, question)
    log(f"[PLAN] {len(plan)} piece(s) of information needed:")
    for item in plan:
        log(f"       - {item}")
    required_calls = len(plan)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    answer, stopped = None, "max_iterations"

    for iteration in range(1, max_iterations + 1):
        log(f"\n{'=' * 64}\nITERATION {iteration}/{max_iterations}\n{'=' * 64}")

        # ---- REASON: the LLM decides what to do next -----------------------
        reply = llm(messages, tools=tools)
        if reply.get("thinking"):
            log(f"[REASONING] {short(reply['thinking'], 300)}")
        calls = reply.get("tool_calls") or []

        # ---- the LLM wants to finish ---------------------------------------
        if not calls:
            if good_calls < required_calls and pushbacks < MAX_PUSHBACKS:
                pushbacks += 1
                log(f"[DECISION] final answer, but only {good_calls} of {required_calls} pieces were researched")
                log("[APP] rejecting the early answer and asking for more evidence")
                messages.append({"role": "assistant", "content": reply.get("content", "")})
                messages.append({"role": "user", "content": (
                    f"Not finished: the request has {required_calls} parts ({'; '.join(plan)}) "
                    f"but you have only made {good_calls} useful tool call(s). "
                    "Call a tool now for a part you have not searched yet."
                )})
                trace.append({"iteration": iteration, "action": "rejected_final", "tool": None,
                              "arguments": None, "observation": None})
                continue
            log("[DECISION] final answer")
            answer, stopped = reply.get("content", "").strip(), "final_answer"
            trace.append({"iteration": iteration, "action": "final_answer", "tool": None,
                          "arguments": None, "observation": None})
            break

        # ---- ACT: Python executes ONE tool call, not the LLM ---------------
        call = calls[0]
        name, raw_args = call.get("name", ""), call.get("arguments", {})
        log(f"[DECISION] call tool: {name}")
        log(f"[ACTION]   arguments: {raw_args}")
        messages.append({"role": "assistant", "content": reply.get("content", ""),
                         "tool_calls": [{"function": {"name": name, "arguments": raw_args if isinstance(raw_args, dict) else {}}}]})

        is_error = False
        try:
            args = validate_tool_call(name, raw_args, tools)
            key = (name, json.dumps(args, sort_keys=True))
            if key in seen_calls:
                raise ToolCallError("You already made this exact call. Use a different query, or give the final answer.")
            seen_calls.add(key)
            text, tool_failed = await call_tool(name, args)
            if tool_failed:
                is_error, text = True, f"ERROR: the tool failed: {text}"
        except ToolCallError as e:
            is_error, text = True, f"ERROR: {e}"
        except Exception as e:  # the tool could not even be reached
            is_error, text = True, f"ERROR: tool execution failed: {e}"

        # ---- OBSERVE: the result goes back into the history ----------------
        if not is_error:
            good_calls += 1
            observations.append(text)
        log(f"[OBSERVATION] {short(text, 450)}")
        messages.append({"role": "tool", "tool_name": name, "content": text})
        trace.append({"iteration": iteration, "action": "tool_error" if is_error else "tool_call",
                      "tool": name, "arguments": raw_args, "observation": text})

    # ---- Iteration limit reached: force an answer from the evidence --------
    if answer is None:
        log(f"\n[APP] iteration limit ({max_iterations}) reached, asking for the best answer from the evidence so far")
        messages.append({"role": "user", "content": (
            "The tool-call limit is reached. Answer now using ONLY the evidence already retrieved, "
            "in the CONFIRMED / NOT CONFIRMED / WARNINGS format. Say clearly what remains unconfirmed.")})
        answer = llm(messages, think=False).get("content", "").strip()

    # ---- Check the answer against what was really retrieved ----------------
    evidence = "\n".join(observations)
    warnings = check_grounding(answer, evidence) if observations else ["no evidence was retrieved"]
    if warnings and observations:
        log(f"[GROUNDING CHECK] {warnings} -> asking for one revision")
        messages.append({"role": "assistant", "content": answer})
        messages.append({"role": "user", "content": (
            "Your answer has problems: " + "; ".join(warnings) + ". Rewrite it using only the retrieved "
            "evidence, with a [file.txt] source after every fact.")})
        answer = llm(messages, think=False).get("content", "").strip() or answer
        warnings = check_grounding(answer, evidence)

    return {"answer": answer, "trace": trace, "warnings": warnings, "stopped": stopped, "plan": plan}
