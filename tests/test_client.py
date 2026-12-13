from client.main import mcp_tools_to_ollama_format


def test_mcp_tool_becomes_ollama_function():
    class Tool:
        name = "search"
        description = "Search ChromaDB"
        input_schema = {"type": "object", "properties": {"query": {"type": "string"}}}

    [converted] = mcp_tools_to_ollama_format([Tool()])
    assert converted["type"] == "function"
    assert converted["function"]["name"] == "search"
    assert converted["function"]["parameters"]["properties"]["query"]["type"] == "string"
