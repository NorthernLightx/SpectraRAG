"""A stdio MCP server that searches a running SpectraRAG API.

It is a client of the REST routes, so the API gains no route and its rate limits
apply. A search returns the final user message of /context (ADR 0033): the
passages, page images and named-figure captions. The reader's system rules are
not sent; the host's own model and instructions write the answer.
"""

from __future__ import annotations

import base64
import json
from typing import Any
from urllib.parse import quote

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ImageContent, TextContent

# A cold API instance loads its models before it answers the first call.
_TIMEOUT_S = 300.0


async def _call(client: httpx.AsyncClient, method: str, path: str, **kw: Any) -> httpx.Response:
    """Send one request; a failure becomes a ToolError, whose message the host sees."""
    try:
        resp = await client.request(method, path, **kw)
    except httpx.HTTPError as exc:
        raise ToolError(f"cannot reach the SpectraRAG API at {client.base_url}: {exc!r}") from exc
    if resp.is_error:
        raise ToolError(f"SpectraRAG API returned {resp.status_code} for {path}: {resp.text[:200]}")
    return resp


def build_server(api_base: str) -> MCPServer:
    """Build the server with two read-only tools over the API at `api_base`."""
    base = api_base.rstrip("/")
    server = MCPServer(
        "spectrarag",
        instructions=(
            "Searches a SpectraRAG corpus of PDFs and recorded talks. Answer from the "
            "returned passages and page images, and cite them by their bracketed ids."
        ),
        # The default INFO logs every API request to the host's log.
        log_level="WARNING",
    )

    def http() -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=base, timeout=_TIMEOUT_S)

    @server.tool()
    async def search_documents(
        question: str, top_k: int = 5, paper_id: str | None = None, page_images: bool = True
    ) -> list[TextContent | ImageContent]:
        """Retrieve passages and page images that answer a question.

        Pass a standalone question: rewrite a follow-up so it names its subject.
        `paper_id` (from list_documents) limits the search to one document. Every
        passage and page image carries an id in square brackets; cite those ids,
        and only those listed as citable. Each page image is a PNG of about half a
        megabyte; set `page_images` to false for passages only.
        """
        body: dict[str, Any] = {"text": question, "top_k": top_k}
        if paper_id:
            body["filters"] = {"paper_id": paper_id}
        async with http() as client:
            results = (await _call(client, "POST", "/query", json=body)).json()["results"]
            ctx = (
                await _call(
                    client,
                    "POST",
                    "/context",
                    json={"question": question, "results": results, "use_images": page_images},
                )
            ).json()
            content = ctx["messages"][-1]["content"]
            parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
            out: list[TextContent | ImageContent] = []
            for part in parts:
                if part["type"] != "page_image":
                    out.append(TextContent(text=part["text"]))
                    continue
                paper = quote(part["paper_id"], safe="")
                png = await _call(client, "GET", f"/pages/{paper}/{paper}_p{part['page']}.png")
                out.append(TextContent(text=part["label"]))
                out.append(
                    ImageContent(data=base64.b64encode(png.content).decode(), mime_type="image/png")
                )
        out.append(TextContent(text="Citable ids: " + ", ".join(ctx["context_ids"])))
        return out

    @server.tool()
    async def list_documents() -> str:
        """List the documents in the corpus: id, title, kind and page count."""
        async with http() as client:
            papers = (await _call(client, "GET", "/papers")).json()
        return json.dumps(
            [
                {
                    "paper_id": p["paper_id"],
                    "title": p.get("title"),
                    "kind": p.get("kind", "pdf"),
                    "pages": p["page_count"],
                }
                for p in papers
            ]
        )

    return server
