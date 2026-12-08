"""Local-fork clock helper and MCP payload parsers for the Bond v2 demo."""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx

from guards import LocalForkGuardError, assert_loopback_url

_NUM_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\b")


def parse_tool_json(content: Any) -> dict[str, Any] | None:
    """Decode JSON returned by an MCP tool (either plain text or content-block list)."""
    if isinstance(content, dict):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        text = "\n".join(parts).strip()
    elif isinstance(content, str):
        text = content.strip()
    else:
        return None

    if not text:
        return None

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def extract_usdc_balance(payload: dict[str, Any] | str) -> Decimal:
    """Extract the buyer's exact USDC balance from a `wallet_status` MCP payload.

    `@agent402-dev/pay-mcp`'s `wallet_status` returns:
        {"balances": {"USDC": "5.00 USDC", "PREQ": "0 PREQ"}, ...}
    """
    data = parse_tool_json(payload) if not isinstance(payload, dict) else payload
    if not isinstance(data, dict):
        raise ValueError("wallet_status payload is not a JSON object.")

    raw_value: Any = None
    balances = data.get("balances")
    if isinstance(balances, dict):
        if "USDC" in balances:
            raw_value = balances["USDC"]
        elif isinstance(balances.get("solana"), dict) and "USDC" in balances["solana"]:
            raw_value = balances["solana"]["USDC"]
    if raw_value is None and "usdc" in data:
        raw_value = data["usdc"]

    if raw_value is None:
        raise ValueError(f"USDC balance missing from wallet_status payload: {data!r}")

    if isinstance(raw_value, (int, float, Decimal)):
        return Decimal(str(raw_value))

    if isinstance(raw_value, str):
        match = _NUM_RE.match(raw_value)
        if match:
            try:
                return Decimal(match.group(1))
            except InvalidOperation as exc:
                raise ValueError(f"Invalid USDC numeric string: {raw_value!r}") from exc

    raise ValueError(f"Unrecognized USDC balance format: {raw_value!r}")


async def advance_fork_clock(
    seller_url: str,
    deal: str,
    *,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Call `POST /fork/advance` on the local demo seller to pass deliver_by + grace."""
    base = assert_loopback_url(seller_url, label="demo seller URL")
    deal_clean = (deal or "").strip()
    if not deal_clean:
        raise LocalForkGuardError("deal address is required to advance the local fork clock.")

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(f"{base}/fork/advance", json={"deal": deal_clean})

    if response.status_code != 200:
        raise RuntimeError(
            f"POST {base}/fork/advance failed with HTTP {response.status_code}: {response.text}"
        )

    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError(f"Unexpected /fork/advance response: {payload!r}")
    return payload
