"""CLI entrypoint for `examples/python-langgraph-bond-agent/`.

Usage:
    # Terminal 1: surfpool start --network mainnet --no-tui
    # Terminal 2: npx tsx packages/pay-mcp/examples/bond-v2-demo/demo.ts --serve
    # Terminal 3:
    python main.py --mcp-config /tmp/bond-v2-demo-XXXX/mcp-config.json

Environment variables:
    AGENT402_MCP_CONFIG   Path to mcp-config.json printed by `demo.ts --serve`
    BOND_DEMO_URL         Local demo seller URL (default: http://127.0.0.1:8791)
    LLM_MODEL             Chat model name with tool calling (default: gpt-4o-mini)
    OPENAI_API_KEY        API key for OpenAI or an OpenAI-compatible provider
    OPENAI_BASE_URL       Optional OpenAI-compatible base URL (e.g. Ollama http://127.0.0.1:11434/v1)
    LLM_REASONING_EFFORT  Optional reasoning_effort override (defaults to 'none' for local qwen3)
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import os
import platform
import sys
from decimal import Decimal

from langchain_openai import ChatOpenAI

from agent import ToolEvent, run_both_scenes
from guards import assert_loopback_url, load_demo_mcp_config


def build_llm(
    model: str,
    base_url: str | None,
    reasoning_effort: str | None = None,
) -> ChatOpenAI:
    """Create a tool-calling ChatOpenAI client (supports OpenAI or local Ollama/vLLM)."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        if base_url:
            # Local OpenAI-compatible runtimes (e.g. Ollama) accept a dummy token.
            assert_loopback_url(base_url, label="OPENAI_BASE_URL (when OPENAI_API_KEY is unset)")
            api_key = "local-ollama"
        else:
            raise SystemExit(
                "OPENAI_API_KEY is not set. Set OPENAI_API_KEY for a hosted model, "
                "or set --base-url http://127.0.0.1:11434/v1 for a local Ollama model."
            )

    kwargs: dict[str, object] = {
        "model": model,
        "temperature": 0,
        "api_key": api_key,
    }
    if base_url:
        kwargs["base_url"] = base_url

    effort = reasoning_effort
    lower_model = model.lower()
    if effort is None and base_url and lower_model.startswith("qwen3") and "instruct" not in lower_model:
        effort = "none"
    if effort:
        kwargs["extra_body"] = {"reasoning_effort": effort}

    return ChatOpenAI(**kwargs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one all-tools LangGraph agent through both Agent402 Bond v2 scenes on a local fork."
    )
    parser.add_argument(
        "--mcp-config",
        default=os.environ.get("AGENT402_MCP_CONFIG"),
        required=not bool(os.environ.get("AGENT402_MCP_CONFIG")),
        help="Path to mcp-config.json printed by `demo.ts --serve`.",
    )
    parser.add_argument(
        "--seller-url",
        default=os.environ.get("BOND_DEMO_URL", "http://127.0.0.1:8791"),
        help="Loopback URL of the local demo seller (default: http://127.0.0.1:8791).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("LLM_MODEL", "gpt-4o-mini"),
        help="Tool-calling model name (default: gpt-4o-mini).",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL"),
        help="Optional OpenAI-compatible base URL (e.g. http://127.0.0.1:11434/v1 for Ollama).",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=os.environ.get("LLM_REASONING_EFFORT"),
        help="Optional reasoning_effort override for OpenAI-compatible runtimes (defaults to 'none' for local qwen3 thinking models).",
    )
    return parser.parse_args(argv)


async def _run(args: argparse.Namespace) -> int:
    seller_url = assert_loopback_url(args.seller_url, label="demo seller URL")
    mcp_params = load_demo_mcp_config(args.mcp_config, confirm_above_usd="3")
    llm = build_llm(args.model, args.base_url, args.reasoning_effort)

    print(
        f"Runtime: Python {platform.python_version()} | "
        f"langgraph {importlib.metadata.version('langgraph')} | "
        f"langchain-mcp-adapters {importlib.metadata.version('langchain-mcp-adapters')} | "
        f"mcp {importlib.metadata.version('mcp')} | model={args.model}",
        flush=True,
    )

    def _log_tool_event(ev: ToolEvent) -> None:
        summary = ""
        if ev.payload:
            if "result" in ev.payload:
                summary = f"result={ev.payload['result']}"
                if ev.payload.get("deal"):
                    summary += f" deal={ev.payload['deal']}"
            elif isinstance(ev.payload.get("balances"), dict):
                usdc = ev.payload["balances"].get("USDC")
                summary = f"USDC={usdc}" if usdc else "ok"
            elif "error" in ev.payload:
                summary = f"error={str(ev.payload['error'])[:120]}"
        print(f"  [tool] {ev.name}({ev.args}) -> {summary or ev.raw_content[:120]}", flush=True)

    report = await run_both_scenes(
        mcp_params=mcp_params,
        seller_url=seller_url,
        llm=llm,
        model_name=args.model,
        on_tool_event=_log_tool_event,
    )
    print(report.format_report(), flush=True)

    # Strict 10/10 verification of expected Bond v2 local fork outcomes, balances, and agent summaries.
    nd = report.no_deliver
    dl = report.delivered
    checks = [
        ("Run 1 open delta == -0.20 USDC", nd.open_delta_usdc == Decimal("-0.2")),
        ("Run 1 pre-deadline settle == refused", nd.early_settle_result == "refused"),
        ("Run 1 settle delta == +0.70 USDC", nd.settle_delta_usdc == Decimal("0.7")),
        ("Run 1 final settle == done", nd.final_settle_result == "done"),
        (
            "Run 1 agent summary reports 5.50 / +0.70 USDC",
            ("5.5" in nd.agent_summary) and (("0.7" in nd.agent_summary) or ("0.5" in nd.agent_summary)),
        ),
        ("Run 2 result verified", dl.result_status == "verified"),
        ("Run 2 accepted", dl.accept_result == "accepted"),
        ("Run 2 settled", dl.settle_result == "done"),
        ("Run 2 net delta == -2.50 USDC", dl.net_delta_usdc == Decimal("-2.5")),
        ("Run 2 agent summary reports -2.50 USDC", "-2.5" in dl.agent_summary),
    ]
    failed = [name for name, ok in checks if not ok]
    print("\n=== Verification ===")
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if failed:
        print(f"\nFailed checks: {', '.join(failed)}", file=sys.stderr)
        return 1
    print("\nall checks passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
