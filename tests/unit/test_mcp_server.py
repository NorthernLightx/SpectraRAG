"""spectrarag mcp: a stdio MCP server that searches through the REST API."""

import base64
import json
import sys
from typing import Any

import httpx
import pytest
import respx
from mcp import Client
from mcp.types import ImageContent, TextContent

from src.cli import main
from src.mcp_server import build_server

API = "http://api.test"
_RESULTS = [
    {"chunk_id": "P1::p3::c7", "paper_id": "P1", "score": 0.9, "text": "chunk text"},
    {"chunk_id": "P1::p3::page", "paper_id": "P1", "score": 0.8, "text": "[Page image P1 p3]"},
]
_PNG = b"\x89PNG\r\n\x1a\nfake"
_CONTEXT = {
    "messages": [
        {"role": "system", "content": "reader rules"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "[P1::p3::c7]\nchunk text"},
                {
                    "type": "page_image",
                    "paper_id": "P1",
                    "page": 3,
                    "label": "[page image P1::p3::page]",
                },
                {"type": "text", "text": "Question: what?"},
            ],
        },
    ],
    "injected": [],
    "context_ids": ["P1::p3::c7", "P1::p3::page"],
    "prompt_version": "v1-test",
}


async def test_only_the_read_tools_are_exposed() -> None:
    async with Client(build_server(API)) as client:
        names = {t.name for t in (await client.list_tools()).tools}
    assert names == {"search_documents", "list_documents"}


@respx.mock
async def test_search_returns_the_reader_context_with_page_images() -> None:
    query = respx.post(f"{API}/query").mock(
        return_value=httpx.Response(200, json={"results": _RESULTS})
    )
    context = respx.post(f"{API}/context").mock(return_value=httpx.Response(200, json=_CONTEXT))
    respx.get(f"{API}/pages/P1/P1_p3.png").mock(return_value=httpx.Response(200, content=_PNG))

    async with Client(build_server(API)) as client:
        res = await client.call_tool(
            "search_documents", {"question": "what?", "top_k": 3, "paper_id": "P1"}
        )

    assert not res.is_error
    assert json.loads(query.calls.last.request.content) == {
        "text": "what?",
        "top_k": 3,
        "filters": {"paper_id": "P1"},
    }
    # /context receives the /query results unchanged: one reader context for every client.
    sent = json.loads(context.calls.last.request.content)
    assert sent["question"] == "what?"
    assert sent["results"] == _RESULTS
    kinds = [(c.type, getattr(c, "text", None)) for c in res.content]
    assert kinds == [
        ("text", "[P1::p3::c7]\nchunk text"),
        ("text", "[page image P1::p3::page]"),
        ("image", None),
        ("text", "Question: what?"),
        ("text", "Citable ids: P1::p3::c7, P1::p3::page"),
    ]
    image = res.content[2]
    assert isinstance(image, ImageContent)
    assert image.mime_type == "image/png"
    assert base64.b64decode(image.data) == _PNG


@pytest.mark.parametrize(
    ("mock", "expected"),
    [
        ({"return_value": httpx.Response(429, text="Rate limit exceeded")}, "returned 429"),
        ({"side_effect": httpx.ConnectError("refused")}, "cannot reach"),
    ],
)
@respx.mock
async def test_search_tells_the_host_why_the_api_failed(
    mock: dict[str, Any], expected: str
) -> None:
    respx.post(f"{API}/query").mock(**mock)
    async with Client(build_server(API)) as client:
        res = await client.call_tool("search_documents", {"question": "what?"})
    assert res.is_error
    assert isinstance(res.content[0], TextContent)
    assert expected in res.content[0].text


@respx.mock
async def test_list_documents_returns_ids_and_titles() -> None:
    respx.get(f"{API}/papers").mock(
        return_value=httpx.Response(
            200,
            json=[
                {"paper_id": "P1", "is_arxiv": True, "page_count": 12, "title": "A paper"},
                {"paper_id": "T1", "is_arxiv": False, "page_count": 30, "kind": "video"},
            ],
        )
    )
    async with Client(build_server(API)) as client:
        res = await client.call_tool("list_documents", {})
    assert not res.is_error
    assert isinstance(res.content[0], TextContent)
    assert json.loads(res.content[0].text) == [
        {"paper_id": "P1", "title": "A paper", "kind": "pdf", "pages": 12},
        {"paper_id": "T1", "title": None, "kind": "video", "pages": 30},
    ]


def test_cli_names_the_extra_when_mcp_is_missing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Drop the cached package so the import fails at `mcp`, as it does uninstalled.
    for name in [n for n in sys.modules if n.startswith("mcp.")] + ["src.mcp_server"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "mcp", None)
    assert main(["mcp"]) == 1
    assert "uv sync --extra mcp" in capsys.readouterr().err
