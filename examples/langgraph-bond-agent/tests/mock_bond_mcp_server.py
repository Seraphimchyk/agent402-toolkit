"""Real stdio MCP server implementing Agent402 Bond v2 semantics for offline tests.

Communicates with the test's local HTTP demo-fork coordinator (on 127.0.0.1) so
`POST /fork/advance` from the harness advances the exact same fork clock that
`bond_v2_settle` checks.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from typing import Any

from mcp.server.fastmcp import FastMCP

RPC_URL = os.environ["X402_RPC_URL"].rstrip("/")
CONFIRM_ABOVE = float(os.environ.get("X402_BOND_CONFIRM_ABOVE_USD", "0") or "0")

mcp = FastMCP("agent402-pay")


def _rpc(path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{RPC_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


@mcp.tool()
def wallet_status() -> str:
    """Read-only buyer wallet address, network, and USDC balance."""
    return json.dumps(_rpc("/mock/wallet_status"))


@mcp.tool()
def bond_v2_quote(url: str) -> str:
    """Fetch Bond v2 seller quote and verify policy rules."""
    return json.dumps(_rpc("/mock/quote", {"url": url}))


@mcp.tool()
def bond_v2_start(url: str, input: str) -> str:
    """Open a Bond v2 deal locking buyer deposit and seller bond."""
    if CONFIRM_ABOVE < 2.5:
        return json.dumps(
            {
                "result": "confirmation_required",
                "message": "Purchase requires confirmation; set X402_BOND_CONFIRM_ABOVE_USD=3 on local fork.",
            }
        )
    return json.dumps(_rpc("/mock/start", {"url": url, "input": input}))


@mcp.tool()
def bond_v2_result(url: str, deal: str) -> str:
    """Fetch delivered work and verify against the seller's on-chain output hash."""
    return json.dumps(_rpc("/mock/result", {"url": url, "deal": deal}))


@mcp.tool()
def bond_v2_accept(url: str, deal: str) -> str:
    """Verify delivery again and pay the remaining price to the seller."""
    if CONFIRM_ABOVE < 2.5:
        return json.dumps({"result": "confirmation_required"})
    return json.dumps(_rpc("/mock/accept", {"url": url, "deal": deal}))


@mcp.tool()
def bond_v2_settle(deal: str) -> str:
    """Settle a Bond v2 deal after deliver_by + grace or after buyer acceptance."""
    return json.dumps(_rpc("/mock/settle", {"deal": deal}))


if __name__ == "__main__":
    mcp.run(transport="stdio")
