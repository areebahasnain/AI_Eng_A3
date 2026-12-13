"""
Tests for the ReAct loop. The LLM is a scripted fake, so every behaviour
(early stop, bad tool name, bad arguments, tool failure, repeated call,
iteration limit) can be triggered on purpose.
"""

import json

from client.react import run_react, validate_tool_call

TOOLS = [
    {"type": "function", "function": {
        "name": "search", "description": "search",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                       "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "list_documents", "description": "list",
        "parameters": {"type": "object", "properties": {}}}},
]

GOOD = "[1] source: faq.txt | section: ANIMALS (distance: 0.2)\nDogs are welcome on the terrace."


def call(name, **arguments):
    return {"content": "", "thinking": "", "tool_calls": [{"name": name, "arguments": arguments}]}


def say(text):
    return {"content": text, "thinking": "", "tool_calls": []}


class FakeLLM:
    """Plays back scripted replies and records every call it receives."""

    def __init__(self, plan, replies):
        self.plan = plan
        self.replies = list(replies)
        self.calls = []

    def __call__(self, messages, tools=None, think=None, format=None):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools, "think": think})
        if format is not None:
            return say(json.dumps({"questions": self.plan}))
        return self.replies.pop(0)


def fake_tool(results=None, fail_with=None):
    log = []

    async def call_tool(name, arguments):
        log.append((name, arguments))
        if fail_with:
            raise fail_with
        return (results or GOOD), False
    call_tool.log = log
    return call_tool


quiet = lambda *a, **k: None  # noqa: E731


async def test_three_dependent_calls_then_final_answer():
    llm = FakeLLM(["animals", "food", "allergies"], [
        call("search", query="animals"), call("search", query="food menu"), call("search", query="allergies"),
        say("CONFIRMED: dogs on the terrace [faq.txt]\nNOT CONFIRMED: cats"),
    ])
    tool = fake_tool()
    result = await run_react(llm, tool, TOOLS, "q", log=quiet)

    assert [t["action"] for t in result["trace"]] == ["tool_call"] * 3 + ["final_answer"]
    assert [c[1]["query"] for c in tool.log] == ["animals", "food menu", "allergies"]
    assert result["stopped"] == "final_answer" and result["warnings"] == []

    # History is kept: on iteration 4 the LLM sees all three results.
    last_messages = llm.calls[-1]["messages"]
    assert sum(1 for m in last_messages if m["role"] == "tool") == 3
    assert sum(1 for m in last_messages if m.get("tool_calls")) == 3


async def test_simple_question_stops_after_one_call():
    llm = FakeLLM(["hours"], [call("search", query="friday hours"), say("Closes at 22:00 [faq.txt]")])
    result = await run_react(llm, fake_tool(), TOOLS, "q", log=quiet)
    assert [t["action"] for t in result["trace"]] == ["tool_call", "final_answer"]


async def test_early_final_answer_is_rejected_then_agent_continues():
    llm = FakeLLM(["animals", "food"], [
        call("search", query="animals"),
        say("Dogs are fine [faq.txt]"),                       # too early: food not researched
        call("search", query="food"),
        say("Dogs outside, food listed [faq.txt]"),
    ])
    result = await run_react(llm, fake_tool(), TOOLS, "q", log=quiet)
    assert [t["action"] for t in result["trace"]] == ["tool_call", "rejected_final", "tool_call", "final_answer"]
    assert "only made 1 useful tool call" in llm.calls[3]["messages"][-1]["content"]


async def test_rejection_happens_at_most_twice():
    llm = FakeLLM(["a", "b", "c"], [say("one [faq.txt]"), say("two [faq.txt]"), say("three [faq.txt]")])
    tool = fake_tool()
    result = await run_react(llm, tool, TOOLS, "q", log=quiet)
    assert [t["action"] for t in result["trace"]].count("rejected_final") == 2
    assert result["stopped"] == "final_answer"


async def test_unknown_tool_is_reported_to_the_llm_and_not_executed():
    llm = FakeLLM(["x"], [call("delete_everything"), call("search", query="x"), say("ok [faq.txt]")])
    tool = fake_tool()
    result = await run_react(llm, tool, TOOLS, "q", log=quiet)
    assert result["trace"][0]["action"] == "tool_error"
    assert "Unknown tool 'delete_everything'" in result["trace"][0]["observation"]
    assert [c[0] for c in tool.log] == ["search"]  # the bad call never reached the tool


async def test_malformed_arguments_are_reported():
    # missing required 'query'; the retry then succeeds
    llm = FakeLLM(["x"], [call("search"), call("search", query="x"), say("ok [faq.txt]")])
    tool = fake_tool()
    result = await run_react(llm, tool, TOOLS, "q", log=quiet)
    assert result["trace"][0]["action"] == "tool_error"
    assert "needs the argument 'query'" in result["trace"][0]["observation"]
    assert len(tool.log) == 1  # only the corrected call was executed


def test_validate_tool_call_cases():
    assert validate_tool_call("search", '{"query": "x", "top_k": "3"}', TOOLS) == {"query": "x", "top_k": 3}
    for bad_args, fragment in [
        ("{not json", "not valid JSON"),
        ('["a"]', "JSON object"),
        ({"query": 5}, "must be a string"),
        ({"query": "x", "top_k": "many"}, "must be an integer"),
        ({"query": "x", "colour": "red"}, "no argument 'colour'"),
    ]:
        try:
            validate_tool_call("search", bad_args, TOOLS)
        except Exception as e:
            assert fragment in str(e), (bad_args, str(e))
        else:
            raise AssertionError(f"accepted {bad_args!r}")


async def test_tool_exception_becomes_an_observation_and_loop_continues():
    # no evidence could be retrieved, so early answers are pushed back twice, then accepted
    llm = FakeLLM(["x"], [call("search", query="x")] + [say("I could not retrieve anything.")] * 3)
    result = await run_react(llm, fake_tool(fail_with=RuntimeError("server died")), TOOLS, "q", log=quiet)
    assert result["trace"][0]["action"] == "tool_error"
    assert "server died" in result["trace"][0]["observation"]
    assert result["warnings"] == ["no evidence was retrieved"]


async def test_repeated_identical_call_is_not_executed_twice():
    llm = FakeLLM(["x"], [call("search", query="dogs"), call("search", query="dogs"), say("Dogs [faq.txt]")])
    tool = fake_tool()
    result = await run_react(llm, tool, TOOLS, "q", log=quiet)
    assert len(tool.log) == 1
    assert "already made this exact call" in result["trace"][1]["observation"]


async def test_iteration_limit_forces_a_safe_answer():
    replies = [call("search", query=f"q{i}") for i in range(3)] + [say("Best effort [faq.txt]")]
    llm = FakeLLM(["a"], replies)
    result = await run_react(llm, fake_tool(), TOOLS, "q", max_iterations=3, log=quiet)
    assert result["stopped"] == "max_iterations"
    assert result["answer"] == "Best effort [faq.txt]"
    forced = llm.calls[-1]
    assert forced["think"] is False and forced["tools"] is None
    assert "limit is reached" in forced["messages"][-1]["content"]


async def test_answer_citing_unretrieved_source_triggers_one_revision():
    llm = FakeLLM(["x"], [
        call("search", query="x"),
        say("Cats are welcome [menu_food.txt]"),          # never retrieved
        say("Not specified; dogs only [faq.txt]"),        # revised
    ])
    result = await run_react(llm, fake_tool(), TOOLS, "q", log=quiet)
    assert result["answer"] == "Not specified; dogs only [faq.txt]"
    assert result["warnings"] == []


async def test_invalid_plan_falls_back_to_the_question():
    class BadPlan(FakeLLM):
        def __call__(self, messages, tools=None, think=None, format=None):
            if format is not None:
                return say("not json at all")
            return super().__call__(messages, tools, think, format)

    llm = BadPlan([], [call("search", query="x"), say("ok [faq.txt]")])
    result = await run_react(llm, fake_tool(), TOOLS, "q", log=quiet)
    assert result["plan"] == ["q"]
