"""Unit and real-stdio-MCP end-to-end tests for examples/langgraph-bond-agent."""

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
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from agent import run_both_scenes  # noqa: E402
from guards import (  # noqa: E402
    LocalForkGuardError,
    assert_loopback_url,
    assert_temp_keypair_path,
    load_demo_mcp_config,
)
from harness import advance_fork_clock, extract_usdc_balance, parse_tool_json  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Guard & parser unit tests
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
# 2. End-to-end real stdio MCP + real LangGraph StateGraph integration test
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


class _ScriptedBondChatModel(BaseChatModel):
    """Deterministic tool-calling ChatModel to exercise the real LangGraph ToolNode & MCP tools."""

    seller_url: str

    @property
    def _llm_type(self) -> str:
        return "scripted-bond-v2-test-llm"

    def bind_tools(self, tools: Any, **kwargs: Any) -> BaseChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        user_texts = [str(m.content) for m in messages if m.type == "human"]
        latest_user = user_texts[-1] if user_texts else ""

        def _last_deal() -> str:
            for tm in reversed(tool_msgs):
                parsed = parse_tool_json(tm.content)
                if parsed and parsed.get("deal"):
                    return str(parsed["deal"])
            raise AssertionError("Expected a deal address from bond_v2_start")

        # Phase 1A: no-deliver open (quote + start)
        if "Run Scene 1 (no-deliver) step 1" in latest_user:
            n = len(tool_msgs)
            if n == 0:
                msg = AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "c1", "name": "bond_v2_quote", "args": {"url": self.seller_url}},
                        {
                            "id": "c2",
                            "name": "bond_v2_start",
                            "args": {"url": self.seller_url, "input": "Agent402 LangGraph demo: no-deliver"},
                        },
                    ],
                )
            else:
                msg = AIMessage(content=f"Opened no-deliver deal {_last_deal()}.")
            return ChatResult(generations=[ChatGeneration(message=msg)])

        # Phase 1A-precheck: not_delivered + early settle refused
        if "Run Scene 1 (no-deliver) step 2" in latest_user:
            match = re.search(r"for deal\s+(\S+)\s+against", latest_user)
            assert match is not None
            deal_id = match.group(1)
            n = len(tool_msgs)
            if n == 0:
                msg = AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "c3", "name": "bond_v2_result", "args": {"url": self.seller_url, "deal": deal_id}},
                        {"id": "c4", "name": "bond_v2_settle", "args": {"deal": deal_id}},
                    ],
                )
            else:
                msg = AIMessage(content=f"Deal {deal_id}: result=not_delivered, early settle=refused.")
            return ChatResult(generations=[ChatGeneration(message=msg)])

        # Phase 1B: settle after /fork/advance (fresh compact message list)
        if "Scene 1 (no-deliver) settlement:" in latest_user:
            match = re.search(r"deal\s+(\S+)\s+was opened", latest_user)
            assert match is not None
            deal_id = match.group(1)
            n = len(tool_msgs)
            if n == 0:
                msg = AIMessage(
                    content="",
                    tool_calls=[{"id": "c5", "name": "bond_v2_settle", "args": {"deal": deal_id}}],
                )
            elif n == 1:
                msg = AIMessage(content="", tool_calls=[{"id": "c6", "name": "wallet_status", "args": {}}])
            else:
                msg = AIMessage(
                    content=f"Settled SellerDefault for {deal_id}: buyer went 5.00 -> 4.80 (-0.20) -> 5.50 (+0.70, net +0.50 USDC)."
                )
            return ChatResult(generations=[ChatGeneration(message=msg)])

        # Phase 2A: delivered job open (quote + start)
        if "Run Scene 2 (delivered job) step 1" in latest_user:
            n = len(tool_msgs)
            if n == 0:
                # Emit both in one turn to also prove sequential execution order!
                msg = AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "d1", "name": "bond_v2_quote", "args": {"url": self.seller_url}},
                        {
                            "id": "d2",
                            "name": "bond_v2_start",
                            "args": {"url": self.seller_url, "input": "Agent402 LangGraph demo: delivered"},
                        },
                    ],
                )
            else:
                msg = AIMessage(content=f"Opened delivered deal {_last_deal()}.")
            return ChatResult(generations=[ChatGeneration(message=msg)])

        # Phase 2B: delivered job verify -> accept -> settle -> wallet_status
        match = re.search(r"opened deal\s+(\S+)\s+against", latest_user)
        assert match is not None
        deal_2 = match.group(1)
        n = len(tool_msgs)
        if n == 0:
            # Emit dependent calls in one turn to prove sequential execution preserves on-chain order!
            msg = AIMessage(
                content="",
                tool_calls=[
                    {"id": "d3", "name": "bond_v2_result", "args": {"url": self.seller_url, "deal": deal_2}},
                    {"id": "d4", "name": "bond_v2_accept", "args": {"url": self.seller_url, "deal": deal_2}},
                    {"id": "d5", "name": "bond_v2_settle", "args": {"deal": deal_2}},
                    {"id": "d6", "name": "wallet_status", "args": {}},
                ],
            )
        else:
            msg = AIMessage(
                content=f"Verified, accepted, and settled delivered deal {deal_2}: buyer net -2.50 USDC (5.50 -> 3.00 USDC)."
            )
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.mark.asyncio
async def test_run_both_scenes_real_stdio_mcp_and_langgraph(tmp_path: Path) -> None:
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
        llm = _ScriptedBondChatModel(seller_url=base_url)

        report = await run_both_scenes(
            mcp_params=mcp_params,
            seller_url=base_url,
            llm=llm,
            model_name="scripted-test-model",
        )

        # Verify Run 1 (no-deliver): -0.2 at open, +0.7 at settle (net +0.5 USDC)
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

        # Verify Run 2 (delivered): verified hash -> accepted -> settled (net -2.5 USDC)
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
