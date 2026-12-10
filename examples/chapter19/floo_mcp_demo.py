"""Discover tools on Floo's remote MCP server over Streamable HTTP.

Floo builds and runs production web apps for agents (hosting, Postgres,
auth, scheduled jobs and storage), managed through MCP. Unlike the
in-process example in mcp_demo.py, this connects to a real remote service,
so it needs your own Floo API key in the FLOO_KEY environment variable.
It only lists tools; it does not call any tool that changes state.
"""

import asyncio
import os

import httpx2

from mcp import Client
from mcp.client.streamable_http import streamable_http_client

FLOO_MCP_URL = "https://api.getfloo.com/mcp"


async def main() -> None:
    floo_key = os.environ.get("FLOO_KEY")
    if not floo_key:
        raise SystemExit("Set FLOO_KEY to your Floo API key first.")

    # Headers and timeouts live on the httpx2 client you pass in; there is
    # no headers= keyword on streamable_http_client itself.
    async with httpx2.AsyncClient(
        headers={"Authorization": f"Bearer {floo_key}"},
        timeout=httpx2.Timeout(30.0, read=300.0),
    ) as http_client:
        transport = streamable_http_client(FLOO_MCP_URL, http_client=http_client)
        async with Client(transport) as client:
            tools = await client.list_tools()
            print(f"{client.protocol_version}: {len(tools.tools)} tools")
            for tool in tools.tools:
                print(f"- {tool.name}")


if __name__ == "__main__":
    asyncio.run(main())
