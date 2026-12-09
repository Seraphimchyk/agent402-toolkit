"""Local-fork safety guards for `examples/python-langgraph-bond-agent/`.

This example is strictly for a local Surfpool mainnet fork with throwaway
wallets created by `packages/pay-mcp/examples/bond-v2-demo/demo.ts --serve`.
It refuses any non-loopback RPC or demo seller URL, refuses keypair files
stored inside the repository tree, and never reads the throwaway key file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from mcp import StdioServerParameters

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


class LocalForkGuardError(ValueError):
    """Raised when a URL, RPC endpoint, or key file violates local-fork guards."""


def assert_loopback_url(url: str, label: str = "URL") -> str:
    """Validate that `url` uses plain http on a loopback host only."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise LocalForkGuardError(f"{label} is required and must be a local http URL.")

    parsed = urlparse(cleaned)
    if parsed.scheme != "http":
        raise LocalForkGuardError(
            f"{label} must use http on loopback (got scheme {parsed.scheme!r}): {cleaned}"
        )
    if parsed.username is not None or parsed.password is not None:
        raise LocalForkGuardError(f"{label} must not embed credentials: {cleaned}")

    host = (parsed.hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        raise LocalForkGuardError(
            f"Refusing non-local {label} host {host!r}; only 127.0.0.1, localhost, or ::1 are allowed."
        )

    return cleaned.rstrip("/")


def assert_temp_keypair_path(keypair_path: str, repo_root: Path | None = None) -> None:
    """Reject empty keypair paths or key files located inside the repository.

    Inspects the path only; never opens or reads the throwaway keypair file.
    """
    if not keypair_path or not isinstance(keypair_path, str):
        raise LocalForkGuardError("MCP env is missing X402_KEYPAIR_PATH.")

    resolved_key = Path(keypair_path).expanduser().resolve()
    check_root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    try:
        resolved_key.relative_to(check_root)
    except ValueError:
        return
    raise LocalForkGuardError(
        f"Refusing X402_KEYPAIR_PATH inside the repository tree ({resolved_key}); "
        "keep the throwaway key in the temporary folder created by demo.ts --serve."
    )


def load_demo_mcp_config(
    config_path: str | Path,
    *,
    confirm_above_usd: str | None = "3",
    repo_root: Path | None = None,
) -> StdioServerParameters:
    """Load the stdio MCP config printed by `demo.ts --serve` and enforce local guards.

    Preserves `command`, `args`, and every `env` variable unchanged, and optionally
    adds `X402_BOND_CONFIRM_ABOVE_USD` (default `"3"`) for MCP clients without
    interactive elicitation — strictly after verifying `X402_RPC_URL` is loopback.
    """
    path = Path(config_path).expanduser()
    if not path.is_file():
        raise LocalForkGuardError(f"MCP config file not found: {path}")

    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LocalForkGuardError(f"Invalid JSON in MCP config {path}: {exc}") from exc

    servers = raw.get("mcpServers") if isinstance(raw, dict) else None
    entry = servers.get("agent402-pay") if isinstance(servers, dict) else None
    if not isinstance(entry, dict):
        raise LocalForkGuardError(
            f"MCP config {path} must contain mcpServers['agent402-pay']."
        )

    command = entry.get("command")
    args = entry.get("args")
    env_raw = entry.get("env")
    if not isinstance(command, str) or not command.strip():
        raise LocalForkGuardError("mcpServers['agent402-pay'].command must be a non-empty string.")
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise LocalForkGuardError("mcpServers['agent402-pay'].args must be a list of strings.")
    if not isinstance(env_raw, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env_raw.items()
    ):
        raise LocalForkGuardError("mcpServers['agent402-pay'].env must be a string-to-string map.")

    rpc_url = env_raw.get("X402_RPC_URL", "")
    assert_loopback_url(rpc_url, label="X402_RPC_URL")
    assert_temp_keypair_path(env_raw.get("X402_KEYPAIR_PATH", ""), repo_root=repo_root)

    # Inherit process PATH/HOME/etc. so `npx tsx` can resolve Node, while keeping
    # every variable from demo.ts --serve intact and overriding any host collision.
    merged_env = dict(os.environ)
    merged_env.update(env_raw)
    if confirm_above_usd is not None and "X402_BOND_CONFIRM_ABOVE_USD" not in env_raw:
        merged_env["X402_BOND_CONFIRM_ABOVE_USD"] = str(confirm_above_usd)

    return StdioServerParameters(command=command, args=list(args), env=merged_env)
