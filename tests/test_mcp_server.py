"""The tools are called directly, without starting the server process."""

from server.main import mcp


def text_of(result):
    return result.content[0].text


async def test_three_tools_are_registered_with_descriptions():
    tools = {t.name: t for t in await mcp.list_tools()}
    assert set(tools) == {"search", "list_documents", "get_document"}
    assert all(t.description for t in tools.values())
    assert tools["search"].input_schema["required"] == ["query"]


async def test_search_returns_source_section_and_distance():
    text = text_of(await mcp.call_tool("search", {"query": "can I bring a dog", "top_k": 3}))
    assert "source:" in text and "section:" in text and "distance:" in text
    assert "faq.txt" in text


async def test_search_respects_top_k():
    text = text_of(await mcp.call_tool("search", {"query": "coffee", "top_k": 2}))
    assert text.count("source:") == 2


async def test_search_default_top_k():
    text = text_of(await mcp.call_tool("search", {"query": "coffee"}))
    assert text.count("source:") == 5


async def test_list_documents():
    names = text_of(await mcp.call_tool("list_documents", {})).splitlines()
    assert len(names) == 7 and "faq.txt" in names


async def test_get_document_returns_the_whole_file():
    text = text_of(await mcp.call_tool("get_document", {"name": "hours_access.txt"}))
    assert "Friday: 8:00 to 22:00" in text and "WHERE WE ARE" in text


async def test_get_document_rejects_unknown_names_and_paths():
    for bad in ("nope.txt", "../pyproject.toml", "/etc/passwd"):
        text = text_of(await mcp.call_tool("get_document", {"name": bad}))
        assert text.startswith("There is no document named")
