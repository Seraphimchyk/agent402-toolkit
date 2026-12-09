"""Unit and real-stdio-MCP end-to-end tests for `examples/python-langgraph-bond-agent/`."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from agent import (  # noqa: E402
    BOND_V2_TOOL_NAMES,
    POST_DELIVERED_SETTLE_FOLLOWUP,
    POST_SETTLE_BALANCE_FOLLOWUP,
    SYSTEM_PROMPT,
    build_bond_agent,
    run_both_scenes,
)
from guards import (  # noqa: E402
    LocalForkGuardError,
    assert_loopback_url,
    assert_temp_keypair_path,
    load_demo_mcp_config,
)
from harness import advance_fork_clock, extract_usdc_balance, parse_tool_json  # noqa: E402
from main import build_llm  # noqa: E402

_FORBIDDEN_PROMPT_RE = re.compile(r"(bond_v2_|wallet_status|^\s*\d+\.\s+)", re.MULTILINE)


# ---------------------------------------------------------------------------
# 1. Guard, prompt-purity & parser unit tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://127.0.0.1:8899", "http://127.0.0.1:8899"),
        ("http://127.0.0.1:8791/", "http://127.0.0.1:8791"),
        ("http://localhost:8899", "http://localhost:8899"),
        ("http://[::1]:8791/", "http://[::1]:8791"),
    ],
)
def test_assert_loopback_url_allows_local_http(url: str, expected: str) -> None:
    assert assert_loopback_url(url) == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "https://api.mainnet-beta.solana.com",
        "https://127.0.0.1:8899",
        "http://192.168.1.10:8899",
        "http://example.com:8791",
        "http://user:pass@127.0.0.1:8791",
        "ws://127.0.0.1:8900",
    ],
)
def test_assert_loopback_url_rejects_non_local_or_mainnet(bad_url: str) -> None:
    with pytest.raises(LocalForkGuardError):
        assert_loopback_url(bad_url, label="X402_RPC_URL")


def test_system_prompt_is_pure_goal_level() -> None:
    assert not _FORBIDDEN_PROMPT_RE.search(SYSTEM_PROMPT)
    assert not _FORBIDDEN_PROMPT_RE.search(POST_SETTLE_BALANCE_FOLLOWUP)
    assert not _FORBIDDEN_PROMPT_RE.search(POST_DELIVERED_SETTLE_FOLLOWUP)


def test_build_llm_disables_qwen3_thinking_only_on_local_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    qwen3_local = build_llm("qwen3:8b", "http://127.0.0.1:11434/v1")
    assert qwen3_local.extra_body == {"reasoning_effort": "none"}

    qwen25_local = build_llm("qwen2.5:7b", "http://127.0.0.1:11434/v1")
    assert qwen25_local.extra_body is None

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    hosted = build_llm("gpt-4o-mini", None)
    assert hosted.extra_body is None


def test_load_demo_mcp_config_preserves_env_and_injects_confirm_on_loopback(tmp_path: Path) -> None:
    key_file = tmp_path / "buyer.json"
    key_file.write_text("[1,2,3]", encoding="utf-8")
    cfg_path = tmp_path / "mcp-config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "agent402-pay": {
                        "command": "npx",
                        "args": ["tsx", "/tmp/server.ts"],
                        "env": {
                            "X402_BOND_SELLERS": "SellerPubkey111",
                            "X402_BOND_MAX_USD": "3",
                            "X402_MAX_USD_PER_DAY": "5",
                            "X402_ALLOWED_DOMAINS": "127.0.0.1:8791",
                            "X402_BOND_V2_PROGRAM": "Dpvdw53zwFbNhNp4KiTBXS1SNge467M8frtHn2Gr36Ev",
                            "X402_KEYPAIR_PATH": str(key_file),
                            "X402_RPC_URL": "http://127.0.0.1:8899",
                            "X402_HISTORY_PATH": str(tmp_path / "history.jsonl"),
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    params = load_demo_mcp_config(cfg_path, confirm_above_usd="3", repo_root=EXAMPLE_DIR)
    assert params.command == "npx"
    assert params.args == ["tsx", "/tmp/server.ts"]
    assert params.env["X402_RPC_URL"] == "http://127.0.0.1:8899"
    assert params.env["X402_BOND_SELLERS"] == "SellerPubkey111"
    assert params.env["X402_ALLOWED_DOMAINS"] == "127.0.0.1:8791"
    assert params.env["X402_BOND_CONFIRM_ABOVE_USD"] == "3"


def test_load_demo_mcp_config_rejects_mainnet_rpc(tmp_path: Path) -> None:
    cfg_path = tmp_path / "bad-rpc.json"
    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "agent402-pay": {
                        "command": "npx",
                        "args": ["tsx", "/tmp/server.ts"],
                        "env": {
                            "X402_KEYPAIR_PATH": str(tmp_path / "buyer.json"),
                            "X402_RPC_URL": "https://api.mainnet-beta.solana.com",
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(LocalForkGuardError, match="X402_RPC_URL"):
        load_demo_mcp_config(cfg_path, repo_root=EXAMPLE_DIR)


def test_assert_temp_keypair_path_rejects_repo_key() -> None:
    with pytest.raises(LocalForkGuardError, match="repository tree"):
        assert_temp_keypair_path(str(EXAMPLE_DIR / "buyer.json"), repo_root=EXAMPLE_DIR)


def test_extract_usdc_balance_and_parse_tool_json() -> None:
    assert extract_usdc_balance({"balances": {"USDC": "5.00 USDC", "PREQ": "0 PREQ"}}) == Decimal("5.00")
    assert extract_usdc_balance('{"balances": {"USDC": "4.8 USDC"}}') == Decimal("4.8")
    assert parse_tool_json([{"type": "text", "text": '{"result": "opened"}'}]) == {"result": "opened"}
    with pytest.raises(ValueError):
        extract_usdc_balance({"balances": {"PREQ": "10 PREQ"}})


@pytest.mark.asyncio
async def test_advance_fork_clock_rejects_remote_host() -> None:
    with pytest.raises(LocalForkGuardError):
        await advance_fork_clock("https://seller.example.com", "Deal111")


# ---------------------------------------------------------------------------
# 2. End-to-end single-agent all-tools real stdio MCP + LangGraph test
# ---------------------------------------------------------------------------


class _LocalForkState:
    """In-memory Bond v2 fork state matching packages/pay-mcp/examples/bond-v2-demo/demo.ts."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.clock = 1_800_000_000
        self.buyer_usdc = Decimal("5.00")
        self.seller_usdc = Decimal("5.00")
        self.deal_seq = 0
        self.deals: dict[str, dict[str, Any]] = {}
        self.advance_calls: list[str] = []

    def wallet_status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "address": "BuyerFork1111111111111111111111111111111111",
                "network": "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp",
                "balances": {
                    "USDC": f"{self.buyer_usdc:.2f} USDC",
                    "PREQ": "0 PREQ",
                },
            }

    def quote(self, url: str) -> dict[str, Any]:
        return {
            "result": "ok",
            "url": url,
            "terms": {
                "price": "2.5 USDC",
                "sellerBond": "0.5 USDC",
                "buyerDeposit": "0.2 USDC",
                "deliverSeconds": 300,
                "grace": 3600,
            },
        }

    def start(self, url: str, job_input: str) -> dict[str, Any]:
        with self.lock:
            self.deal_seq += 1
            deal = f"DealV2Fork{self.deal_seq:04d}1111111111111111111111111111"
            deliver_by = self.clock + 300
            mark_deadline = deliver_by + 3600
            silent = bool(re.search(r"no-deliver", job_input, re.IGNORECASE))
            self.buyer_usdc -= Decimal("0.20")
            self.seller_usdc -= Decimal("0.50")
            self.deals[deal] = {
                "url": url,
                "input": job_input,
                "silent": silent,
                "deliver_by": deliver_by,
                "mark_deadline": mark_deadline,
                "state": "Open",
                "output_hash": None,
                "work": None,
            }
            return {
                "result": "opened",
                "deal": deal,
                "transaction": f"sig_open_{self.deal_seq}",
                "deposit": "0.2 USDC",
                "balanceOnAccept": "2.3 USDC",
            }

    def result(self, deal: str) -> dict[str, Any]:
        with self.lock:
            d = self.deals.get(deal)
            if not d:
                return {"result": "refused", "reasons": ["unknown deal"]}
            if d["silent"]:
                return {"result": "not_delivered", "deal": deal, "httpStatus": 503}
            work = d["input"].upper()
            digest = hashlib.sha256(f"{deal}|{work}".encode("utf-8")).hexdigest()
            d["work"] = work
            d["output_hash"] = digest
            d["state"] = "Delivered"
            return {
                "result": "verified",
                "deal": deal,
                "work": work,
                "outputHash": digest,
            }

    def accept(self, deal: str) -> dict[str, Any]:
        with self.lock:
            d = self.deals.get(deal)
            if not d or d["state"] != "Delivered" or not d["output_hash"]:
                return {"result": "refused", "deal": deal, "reasons": ["not verified"]}
            self.buyer_usdc -= Decimal("2.30")
            self.seller_usdc += Decimal("2.50")
            d["state"] = "Accepted"
            return {
                "result": "accepted",
                "deal": deal,
                "transaction": f"sig_accept_{deal[:14]}",
                "balancePaid": "2.3 USDC",
            }

    def advance(self, deal: str) -> dict[str, Any]:
        with self.lock:
            d = self.deals.get(deal)
            if not d:
                return {"error": "unknown deal"}
            self.advance_calls.append(deal)
            self.clock = d["mark_deadline"] + 2
            return {
                "deal": deal,
                "clock": str(self.clock),
                "markDeadline": str(d["mark_deadline"]),
            }

    def settle(self, deal: str) -> dict[str, Any]:
        with self.lock:
            d = self.deals.get(deal)
            if not d:
                return {"result": "refused", "deal": deal, "reasons": ["unknown deal"]}
            if d["state"] == "Accepted":
                self.seller_usdc += Decimal("0.50")
                d["state"] = "Closed"
                return {
                    "result": "done",
                    "deal": deal,
                    "transaction": f"sig_settle_acc_{deal[:14]}",
                    "settledNow": True,
                }
            if d["state"] == "Open" and self.clock > d["mark_deadline"]:
                # SellerDefault: buyer recovers 0.2 deposit + 0.5 seller bond = +0.7 USDC
                self.buyer_usdc += Decimal("0.70")
                d["state"] = "Closed"
                return {
                    "result": "done",
                    "deal": deal,
                    "transaction": f"sig_settle_default_{deal[:14]}",
                    "settledNow": True,
                }
            return {
                "result": "refused",
                "deal": deal,
                "reasons": ["not settleable yet (clock before deliver_by + grace)"],
            }


def _start_mock_fork_http_server(state: _LocalForkState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/mock/wallet_status":
                self._send(200, state.wallet_status())
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            if self.path == "/mock/quote":
                self._send(200, state.quote(body["url"]))
            elif self.path == "/mock/start":
                self._send(200, state.start(body["url"], body["input"]))
            elif self.path == "/mock/result":
                self._send(200, state.result(body["deal"]))
            elif self.path == "/mock/accept":
                self._send(200, state.accept(body["deal"]))
            elif self.path == "/mock/settle":
                self._send(200, state.settle(body["deal"]))
            elif self.path == "/fork/advance":
                res = state.advance(body["deal"])
                self._send(200 if "clock" in res else 404, res)
            else:
                self._send(404, {"error": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


class _AuditingGoalDrivenChatModel(BaseChatModel):
    """Deterministic tool-calling ChatModel that records every bound toolset & prompt."""

    seller_url: str
    _bound_tool_sets: list[set[str]] = PrivateAttr(default_factory=list)
    _seen_prompts: list[str] = PrivateAttr(default_factory=list)
    _invocation_tool_sets: list[set[str]] = PrivateAttr(default_factory=list)
    _current_tools: set[str] = PrivateAttr(default_factory=set)
    _scene2_invocations: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "auditing-goal-driven-bond-v2-llm"

    def bind_tools(self, tools: Any, **kwargs: Any) -> BaseChatModel:
        assert "tool_choice" not in kwargs or kwargs["tool_choice"] is None
        names = {getattr(t, "name", str(t)) for t in tools}
        self._bound_tool_sets.append(names)
        self._current_tools = names
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._invocation_tool_sets.append(set(self._current_tools))
        for m in messages:
            if isinstance(m, (SystemMessage, HumanMessage)) and isinstance(m.content, str):
                self._seen_prompts.append(m.content)

        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        human_msgs = [m for m in messages if isinstance(m, HumanMessage)]
        latest_user = str(human_msgs[-1].content) if human_msgs else ""

        def _last_deal() -> str:
            for tm in reversed(tool_msgs):
                parsed = parse_tool_json(tm.content)
                if parsed and parsed.get("deal"):
                    return str(parsed["deal"])
            raise AssertionError("Expected a deal address returned by bond_v2_start")

        # Scene 1, Turn 1 (no-deliver): wallet -> quote -> start -> result -> early settle -> pause
        if "Agent402 LangGraph demo: no-deliver" in latest_user and len(human_msgs) == 1:
            n = len(tool_msgs)
            if n == 0:
                msg = AIMessage(content="", tool_calls=[{"id": "s1_1", "name": "wallet_status", "args": {}}])
            elif n == 1:
                msg = AIMessage(content="", tool_calls=[{"id": "s1_2", "name": "bond_v2_quote", "args": {"url": self.seller_url}}])
            elif n == 2:
                msg = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "s1_3",
                            "name": "bond_v2_start",
                            "args": {"url": self.seller_url, "input": "Agent402 LangGraph demo: no-deliver"},
                        }
                    ],
                )
            elif n == 3:
                msg = AIMessage(
                    content="",
                    tool_calls=[{"id": "s1_4", "name": "bond_v2_result", "args": {"url": self.seller_url, "deal": _last_deal()}}],
                )
            elif n == 4:
                msg = AIMessage(
                    content="",
                    tool_calls=[{"id": "s1_5", "name": "bond_v2_settle", "args": {"deal": _last_deal()}}],
                )
            else:
                msg = AIMessage(content=f"Opened no-deliver deal {_last_deal()}; observed not_delivered and early settle refused.")
            return ChatResult(generations=[ChatGeneration(message=msg)])

        # Scene 1, Turn 2 (continued conversation after /fork/advance): settle -> wallet_status -> summary
        if "moved past the delivery deadline" in latest_user:
            assert len(human_msgs) == 2, "Scene 1 Turn 2 must continue the same conversation history"
            last_human_idx = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
            after_msgs = [m for m in messages[last_human_idx + 1 :] if isinstance(m, ToolMessage)]
            deal_1 = _last_deal()
            if len(after_msgs) == 0:
                msg = AIMessage(
                    content="",
                    tool_calls=[{"id": "s1_6", "name": "bond_v2_settle", "args": {"deal": deal_1}}],
                )
            elif len(after_msgs) == 1:
                msg = AIMessage(content="", tool_calls=[{"id": "s1_7", "name": "wallet_status", "args": {}}])
            else:
                msg = AIMessage(
                    content=(
                        f"Settled SellerDefault for {deal_1}: buyer USDC moved 5.00 -> 4.80 (-0.20 USDC) "
                        "-> 5.50 (+0.70 USDC at settle, net +0.50 USDC)."
                    )
                )
            return ChatResult(generations=[ChatGeneration(message=msg)])

        # Scene 2 (delivered): ONE single agent.ainvoke() call end-to-end
        assert "Agent402 LangGraph demo: delivered" in latest_user
        n = len(tool_msgs)
        if n == 0:
            self._scene2_invocations += 1
            msg = AIMessage(content="", tool_calls=[{"id": "s2_1", "name": "wallet_status", "args": {}}])
        elif n == 1:
            msg = AIMessage(content="", tool_calls=[{"id": "s2_2", "name": "bond_v2_quote", "args": {"url": self.seller_url}}])
        elif n == 2:
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "s2_3",
                        "name": "bond_v2_start",
                        "args": {"url": self.seller_url, "input": "Agent402 LangGraph demo: delivered"},
                    }
                ],
            )
        elif n == 3:
            msg = AIMessage(
                content="",
                tool_calls=[{"id": "s2_4", "name": "bond_v2_result", "args": {"url": self.seller_url, "deal": _last_deal()}}],
            )
        elif n == 4:
            msg = AIMessage(
                content="",
                tool_calls=[{"id": "s2_5", "name": "bond_v2_accept", "args": {"url": self.seller_url, "deal": _last_deal()}}],
            )
        elif n == 5:
            msg = AIMessage(
                content="",
                tool_calls=[{"id": "s2_6", "name": "bond_v2_settle", "args": {"deal": _last_deal()}}],
            )
        elif n == 6:
            msg = AIMessage(content="", tool_calls=[{"id": "s2_7", "name": "wallet_status", "args": {}}])
        else:
            msg = AIMessage(
                content=(
                    f"Verified, accepted, and settled delivered deal {_last_deal()}: "
                    "buyer USDC moved 5.50 -> 3.00 USDC (net -2.50 USDC)."
                )
            )
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.mark.asyncio
async def test_single_agent_all_tools_goal_level_real_stdio_mcp(tmp_path: Path) -> None:
    state = _LocalForkState()
    http_server, base_url = _start_mock_fork_http_server(state)
    try:
        key_file = tmp_path / "buyer.json"
        key_file.write_text("[0]", encoding="utf-8")
        mock_server_script = Path(__file__).resolve().parent / "mock_bond_mcp_server.py"

        cfg_path = tmp_path / "mcp-config.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "agent402-pay": {
                            "command": sys.executable,
                            "args": [str(mock_server_script)],
                            "env": {
                                "X402_KEYPAIR_PATH": str(key_file),
                                "X402_RPC_URL": base_url,
                                "X402_ALLOWED_DOMAINS": base_url.replace("http://", ""),
                                "X402_BOND_MAX_USD": "3",
                            },
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        mcp_params = load_demo_mcp_config(cfg_path, confirm_above_usd="3", repo_root=EXAMPLE_DIR)
        llm = _AuditingGoalDrivenChatModel(seller_url=base_url)

        report = await run_both_scenes(
            mcp_params=mcp_params,
            seller_url=base_url,
            llm=llm,
            model_name="auditing-test-model",
        )

        # Strict architectural assertions requested by review:
        # 1. Exactly ONE agent bind_tools call, with ALL 6 Bond v2 tools bound on every LLM call.
        expected_tools = set(BOND_V2_TOOL_NAMES)
        assert len(llm._bound_tool_sets) == 1
        assert llm._bound_tool_sets[0] == expected_tools
        assert len(llm._invocation_tool_sets) >= 15
        assert all(ts == expected_tools for ts in llm._invocation_tool_sets)

        # 2. Pure goal-level prompts: zero tool names (`bond_v2_*`, `wallet_status`) or numbered steps.
        assert llm._seen_prompts
        for prompt_text in llm._seen_prompts:
            assert not _FORBIDDEN_PROMPT_RE.search(prompt_text), f"Non-goal-level prompt found: {prompt_text!r}"

        # 3. Scene 2 ran in a single agent.ainvoke() call.
        assert llm._scene2_invocations == 1

        # 4. All 8 Bond v2 outcome & balance checks pass.
        nd = report.no_deliver
        assert nd.quote_result == "ok"
        assert nd.open_result == "opened"
        assert nd.result_check == "not_delivered"
        assert nd.early_settle_result == "refused"
        assert state.advance_calls == [nd.deal]
        assert nd.final_settle_result == "done"
        assert nd.before_usdc == Decimal("5.00")
        assert nd.after_open_usdc == Decimal("4.80")
        assert nd.after_settle_usdc == Decimal("5.50")
        assert nd.open_delta_usdc == Decimal("-0.20")
        assert nd.settle_delta_usdc == Decimal("0.70")
        assert nd.net_delta_usdc == Decimal("0.50")

        dl = report.delivered
        assert dl.quote_result == "ok"
        assert dl.open_result == "opened"
        assert dl.result_status == "verified"
        assert dl.delivered_work == "AGENT402 LANGGRAPH DEMO: DELIVERED"
        assert dl.accept_result == "accepted"
        assert dl.settle_result == "done"
        assert dl.before_usdc == Decimal("5.50")
        assert dl.after_settle_usdc == Decimal("3.00")
        assert dl.net_delta_usdc == Decimal("-2.50")

        rendered = report.format_report()
        assert "Run 1: no-deliver" in rendered
        assert "Run 2: delivered" in rendered
        assert "+0.70 USDC" in rendered
        assert "-2.50 USDC" in rendered
    finally:
        http_server.shutdown()
        http_server.server_close()


@pytest.mark.asyncio
async def test_duplicate_refusal_within_same_turn_short_circuits_until_next_human_message() -> None:
    """Identical repeated refusal within one turn short-circuits, then resets on next HumanMessage."""
    from langchain_core.tools import tool as lc_tool

    calls: list[str] = []
    clock_advanced = False

    @lc_tool
    async def mock_settle(deal: str) -> str:
        """Attempt to settle a deal."""
        calls.append(deal)
        if not clock_advanced:
            return json.dumps({"result": "refused", "reasons": ["not settleable yet"]})
        return json.dumps({"result": "done", "transaction": "sig_done_1"})

    class _RepeatingLLM(BaseChatModel):
        _step: int = PrivateAttr(default=0)

        @property
        def _llm_type(self) -> str:
            return "repeating-test"

        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self

        def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
            self._step += 1
            # Turn 1: try mock_settle twice in a row before stopping.
            if self._step in (1, 2):
                msg = AIMessage(
                    content="",
                    tool_calls=[{"id": f"tc_{self._step}", "name": "mock_settle", "args": {"deal": "Deal1"}}],
                )
            elif self._step == 3:
                msg = AIMessage(content="Stopped after refusal.")
            # Turn 2 (after new HumanMessage): settle once and finish.
            elif self._step == 4:
                msg = AIMessage(
                    content="",
                    tool_calls=[{"id": "tc_4", "name": "mock_settle", "args": {"deal": "Deal1"}}],
                )
            else:
                msg = AIMessage(content="Settled.")
            return ChatResult(generations=[ChatGeneration(message=msg)])

    events: list[str] = []
    agent = build_bond_agent(_RepeatingLLM(), [mock_settle], on_tool_event=lambda ev: events.append(ev.name))

    t1 = await agent.ainvoke({"messages": [HumanMessage(content="Try settling early.")]})
    # Tool executed only once in turn 1; second identical call short-circuited cleanly.
    assert calls == ["Deal1"]
    assert len(events) == 1
    assert "frozen" in t1["messages"][-2].content

    clock_advanced = True
    t2 = await agent.ainvoke({"messages": t1["messages"] + [HumanMessage(content="Clock advanced, settle now.")]})
    assert calls == ["Deal1", "Deal1"]
    assert len(events) == 2
    assert '"done"' in t2["messages"][-2].content
@pytest.mark.asyncio
async def test_run1_followup_queries_live_wallet_when_model_stops_after_settle(tmp_path: Path) -> None:
    """Reproduces clean-runner trace where model stops right after `bond_v2_settle -> done` without reading wallet."""
    state = _LocalForkState()
    http_server, seller_url = _start_mock_fork_http_server(state)
    try:
        key_file = tmp_path / "throwaway-buyer.json"
        key_file.write_text("[0,1,2]", encoding="utf-8")
        cfg_path = tmp_path / "mcp-config.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "agent402-pay": {
                            "command": sys.executable,
                            "args": [str(Path(__file__).resolve().parent / "mock_bond_mcp_server.py")],
                            "env": {
                                "X402_KEYPAIR_PATH": str(key_file),
                                "X402_RPC_URL": seller_url,
                                "X402_ALLOWED_DOMAINS": seller_url.replace("http://", ""),
                                "X402_BOND_MAX_USD": "3",
                            },
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        mcp_params = load_demo_mcp_config(cfg_path, confirm_above_usd="3", repo_root=EXAMPLE_DIR)

        class _PrematureSummaryModel(BaseChatModel):
            _bound_tool_sets: list[set[str]] = PrivateAttr(default_factory=list)
            _seen_prompts: list[str] = PrivateAttr(default_factory=list)
            _followup_triggered: bool = PrivateAttr(default=False)

            @property
            def _llm_type(self) -> str:
                return "premature-summary-test"

            def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
                self._bound_tool_sets.append({t.name for t in tools})
                return self

            def _generate(
                self,
                messages: list[BaseMessage],
                stop: Any = None,
                run_manager: Any = None,
                **kwargs: Any,
            ) -> ChatResult:
                for m in messages:
                    if isinstance(m, (SystemMessage, HumanMessage)) and isinstance(m.content, str):
                        if m.content not in self._seen_prompts:
                            self._seen_prompts.append(m.content)

                humans = [m.content for m in messages if isinstance(m, HumanMessage) and isinstance(m.content, str)]
                last_msg = messages[-1]
                tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
                parsed = [parse_tool_json(m.content) or {} for m in tool_msgs]

                def _call(name: str, args: dict[str, Any]) -> ChatResult:
                    return ChatResult(
                        generations=[
                            ChatGeneration(
                                message=AIMessage(
                                    content="",
                                    tool_calls=[{"id": f"tc_{len(tool_msgs)}_{name}", "name": name, "args": args}],
                                )
                            )
                        ]
                    )

                def _say(text: str) -> ChatResult:
                    return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

                if "no-deliver" in humans[0]:
                    if len(humans) == 1:
                        if len(tool_msgs) == 0:
                            return _call("wallet_status", {})
                        if len(tool_msgs) == 1:
                            return _call("bond_v2_quote", {"url": seller_url})
                        if len(tool_msgs) == 2:
                            return _call("bond_v2_start", {"url": seller_url, "input": "Agent402 LangGraph demo: no-deliver"})
                        deal = next(p["deal"] for p in parsed if p.get("deal"))
                        if len(tool_msgs) == 3:
                            return _call("bond_v2_result", {"url": seller_url, "deal": deal})
                        if len(tool_msgs) == 4:
                            return _call("bond_v2_settle", {"deal": deal})
                        return _say(f"Deal {deal} opened; waiting for clock advance.")

                    if len(humans) == 2:
                        deal = next(p["deal"] for p in parsed if p.get("deal"))
                        if isinstance(last_msg, HumanMessage):
                            return _call("bond_v2_settle", {"deal": deal})
                        return _say("Settled! New balance is 5.00 USDC (net 0 USDC).")

                    self._followup_triggered = True
                    if isinstance(last_msg, HumanMessage):
                        return _call("wallet_status", {})
                    return _say("Updated live wallet balance: 5.50 USDC (settle delta +0.70 USDC, net +0.50 USDC).")

                if len(tool_msgs) == 0:
                    return _call("wallet_status", {})
                if len(tool_msgs) == 1:
                    return _call("bond_v2_quote", {"url": seller_url})
                if len(tool_msgs) == 2:
                    return _call("bond_v2_start", {"url": seller_url, "input": "Agent402 LangGraph demo: delivered"})
                deal2 = next(p["deal"] for p in parsed if p.get("deal"))
                if len(tool_msgs) == 3:
                    return _call("bond_v2_result", {"url": seller_url, "deal": deal2})
                if len(tool_msgs) == 4:
                    return _call("bond_v2_accept", {"url": seller_url, "deal": deal2})
                if len(tool_msgs) == 5:
                    return _call("bond_v2_settle", {"deal": deal2})
                if len(tool_msgs) == 6:
                    return _call("wallet_status", {})
                return _say("Delivered and settled. Net change -2.50 USDC (5.50 -> 3.00 USDC).")

        llm = _PrematureSummaryModel()
        report = await run_both_scenes(
            mcp_params=mcp_params,
            seller_url=seller_url,
            llm=llm,
            model_name="premature-summary-test",
        )
        assert llm._followup_triggered is True
        assert llm._bound_tool_sets == [set(BOND_V2_TOOL_NAMES)]
        for prompt_text in llm._seen_prompts:
            assert not _FORBIDDEN_PROMPT_RE.search(prompt_text), f"Forbidden prompt: {prompt_text!r}"
        assert report.no_deliver.tools_called[-1] == "wallet_status"
        assert "5.5" in report.no_deliver.agent_summary
        assert "0.7" in report.no_deliver.agent_summary
        assert "-2.5" in report.delivered.agent_summary
    finally:
        http_server.shutdown()
        http_server.server_close()
