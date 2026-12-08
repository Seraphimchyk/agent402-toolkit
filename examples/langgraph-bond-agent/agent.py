"""LangGraph agent driving `@agent402-dev/pay-mcp` Bond v2 tools over stdio MCP.

Runs two scenes in one `demo.ts --serve` session on a local Surfpool mainnet fork:
  1. `no-deliver` — agent quotes, opens with input containing `no-deliver` (-0.2 USDC),
     observes non-delivery and early-settle refusal, harness advances the local fork
     clock via `POST /fork/advance`, then agent calls `bond_v2_settle` (+0.7 USDC,
     net +0.5 USDC: buyer deposit + seller bond recovered).
  2. `delivered` — agent quotes, opens a normal job, calls `bond_v2_result` to verify
     the delivered output against the seller's on-chain hash, calls `bond_v2_accept`
     and `bond_v2_settle` (buyer net -2.5 USDC).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Awaitable, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import tools_condition
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from guards import assert_loopback_url
from harness import advance_fork_clock, extract_usdc_balance, parse_tool_json

BOND_V2_TOOL_NAMES: tuple[str, ...] = (
    "wallet_status",
    "bond_v2_quote",
    "bond_v2_start",
    "bond_v2_result",
    "bond_v2_accept",
    "bond_v2_settle",
)

SYSTEM_PROMPT = (
    "You are an autonomous buyer agent using the Agent402 Bond v2 MCP tools on a "
    "local Solana mainnet fork. Follow the user's step-by-step instructions strictly, "
    "call the MCP tools directly without fabricating tool results or deal addresses, "
    "never accept work unless bond_v2_result returns result=='verified', and report "
    "the exact USDC balances and transaction signatures returned by the tools."
)


@dataclass
class ToolEvent:
    name: str
    args: dict[str, Any]
    payload: dict[str, Any] | None
    raw_content: str


@dataclass
class NoDeliverSceneResult:
    deal: str
    before_usdc: Decimal
    after_open_usdc: Decimal
    after_settle_usdc: Decimal
    open_delta_usdc: Decimal
    settle_delta_usdc: Decimal
    net_delta_usdc: Decimal
    quote_result: str | None
    open_result: str | None
    result_check: str | None
    early_settle_result: str | None
    fork_advance: dict[str, Any]
    final_settle_result: str | None
    settle_tx: str | None
    tools_called: list[str] = field(default_factory=list)
    agent_summary: str = ""


@dataclass
class DeliveredSceneResult:
    deal: str
    before_usdc: Decimal
    after_settle_usdc: Decimal
    net_delta_usdc: Decimal
    quote_result: str | None
    open_result: str | None
    result_status: str | None
    delivered_work: str | None
    accept_result: str | None
    settle_result: str | None
    accept_tx: str | None
    settle_tx: str | None
    tools_called: list[str] = field(default_factory=list)
    agent_summary: str = ""


@dataclass
class DemoRunReport:
    seller_url: str
    model_name: str
    no_deliver: NoDeliverSceneResult
    delivered: DeliveredSceneResult

    def format_report(self) -> str:
        nd = self.no_deliver
        dl = self.delivered
        lines = [
            f"=== Agent402 Bond v2 LangGraph Demo ({self.model_name}) ===",
            f"Seller URL (local fork only): {self.seller_url}",
            "",
            "--- Run 1: no-deliver (seller defaults; buyer recovers deposit + seller bond) ---",
            f"  Deal:                {nd.deal}",
            f"  Tools called:        {', '.join(nd.tools_called)}",
            f"  Quote / Open:        {nd.quote_result} / {nd.open_result}",
            f"  Delivery check:      {nd.result_check}",
            f"  Early settle:        {nd.early_settle_result} (before deliver_by + grace)",
            f"  Fork clock advanced: clock={nd.fork_advance.get('clock')} (markDeadline={nd.fork_advance.get('markDeadline')})",
            f"  Final settle:        {nd.final_settle_result} (tx={nd.settle_tx})",
            f"  Buyer USDC before:   {nd.before_usdc:.2f} USDC",
            f"  Buyer USDC open:     {nd.after_open_usdc:.2f} USDC (delta {nd.open_delta_usdc:+.2f} USDC)",
            f"  Buyer USDC settled:  {nd.after_settle_usdc:.2f} USDC (settle delta {nd.settle_delta_usdc:+.2f} USDC, net {nd.net_delta_usdc:+.2f} USDC)",
            f"  Agent summary:       {nd.agent_summary}",
            "",
            "--- Run 2: delivered (verified output hash -> accept -> settle) ---",
            f"  Deal:                {dl.deal}",
            f"  Tools called:        {', '.join(dl.tools_called)}",
            f"  Quote / Open:        {dl.quote_result} / {dl.open_result}",
            f"  Result verification: {dl.result_status} (work={dl.delivered_work!r})",
            f"  Accept / Settle:     {dl.accept_result} (tx={dl.accept_tx}) / {dl.settle_result} (tx={dl.settle_tx})",
            f"  Buyer USDC before:   {dl.before_usdc:.2f} USDC",
            f"  Buyer USDC settled:  {dl.after_settle_usdc:.2f} USDC (net {dl.net_delta_usdc:+.2f} USDC)",
            f"  Agent summary:       {dl.agent_summary}",
        ]
        return "\n".join(lines)


def build_bond_agent(llm: BaseChatModel, tools: list[BaseTool]):
    """Compile a LangGraph tool-calling graph that executes MCP tools strictly sequentially.

    Sequential tool execution prevents on-chain race conditions when an LLM emits
    multiple dependent tool calls in one turn (for example `bond_v2_settle` followed
    immediately by `wallet_status`, or `bond_v2_result` followed by `bond_v2_accept`).
    """
    bound_llm = llm.bind_tools(tools)
    tools_by_name = {t.name: t for t in tools}

    async def call_model(state: MessagesState) -> dict[str, list[BaseMessage]]:
        response = await bound_llm.ainvoke(state["messages"])
        return {"messages": [response]}

    async def run_tools_sequentially(state: MessagesState) -> dict[str, list[BaseMessage]]:
        last = state["messages"][-1]
        outputs: list[BaseMessage] = []
        for tc in getattr(last, "tool_calls", None) or []:
            name = str(tc.get("name") or "")
            args = dict(tc.get("args") or {})
            tc_id = str(tc.get("id") or "")
            tool = tools_by_name.get(name)
            if tool is None:
                content = json.dumps({"error": f"unknown tool: {name}"})
            else:
                try:
                    raw = await tool.ainvoke(args)
                    if isinstance(raw, str):
                        content = raw
                    elif isinstance(raw, list):
                        parsed = parse_tool_json(raw)
                        content = json.dumps(parsed) if parsed is not None else json.dumps(raw, default=str)
                    else:
                        content = json.dumps(raw, default=str)
                except Exception as exc:  # noqa: BLE001
                    err_text = str(exc)
                    # `@agent402-dev/pay-mcp` marks expected negative outcomes like
                    # `not_delivered` or pre-deadline `refused` with MCP `isError=True`,
                    # which `langchain-mcp-adapters` surfaces as a ToolException carrying
                    # the original JSON payload. Unwrap it cleanly when present.
                    unwrapped = parse_tool_json(err_text)
                    if unwrapped is None:
                        start_idx, end_idx = err_text.find("{"), err_text.rfind("}")
                        if start_idx != -1 and end_idx > start_idx:
                            unwrapped = parse_tool_json(err_text[start_idx : end_idx + 1])
                    content = json.dumps(unwrapped) if unwrapped is not None else json.dumps({"error": err_text})
            outputs.append(ToolMessage(content=content, tool_call_id=tc_id, name=name))
        return {"messages": outputs}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", run_tools_sequentially)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


def _extract_tool_events(messages: list[BaseMessage]) -> list[ToolEvent]:
    """Pair each AIMessage tool_call with its corresponding ToolMessage response."""
    call_args_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    for msg in messages:
        if isinstance(msg, AIMessage):
            for tc in getattr(msg, "tool_calls", None) or []:
                tc_id = tc.get("id")
                if tc_id:
                    call_args_by_id[tc_id] = (tc.get("name", ""), dict(tc.get("args") or {}))

    events: list[ToolEvent] = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            tc_id = getattr(msg, "tool_call_id", "")
            name, args = call_args_by_id.get(tc_id, (getattr(msg, "name", "") or "", {}))
            payload = parse_tool_json(msg.content)
            raw_text = msg.content if isinstance(msg.content, str) else str(msg.content)
            events.append(ToolEvent(name=name, args=args, payload=payload, raw_content=raw_text))
    return events


def _final_ai_text(messages: list[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            if isinstance(msg.content, str):
                return msg.content.strip()
            return str(msg.content).strip()
    return ""


async def _read_buyer_usdc(session: ClientSession) -> Decimal:
    res = await session.call_tool("wallet_status", {})
    texts = [getattr(c, "text", str(c)) for c in (res.content or [])]
    payload = parse_tool_json("\n".join(texts))
    if payload is None:
        raise RuntimeError(f"Could not parse wallet_status response: {texts!r}")
    return extract_usdc_balance(payload)


def _select_bond_tools(all_tools: list[BaseTool]) -> list[BaseTool]:
    by_name = {t.name: t for t in all_tools}
    missing = [name for name in BOND_V2_TOOL_NAMES if name not in by_name]
    if missing:
        raise RuntimeError(
            f"MCP server is missing expected Bond v2 tools: {missing} (found: {sorted(by_name)})"
        )
    return [by_name[name] for name in BOND_V2_TOOL_NAMES]


async def run_both_scenes(
    mcp_params: StdioServerParameters,
    seller_url: str,
    llm: BaseChatModel,
    *,
    model_name: str = "unknown",
    advance_clock_fn: Callable[[str, str], Awaitable[dict[str, Any]]] = advance_fork_clock,
    recursion_limit: int = 25,
) -> DemoRunReport:
    """Execute both Bond v2 scenes (`no-deliver` and `delivered`) over one MCP session."""
    base_url = assert_loopback_url(seller_url, label="demo seller URL")

    async with stdio_client(mcp_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            all_mcp_tools = await load_mcp_tools(session)
            bond_tools = _select_bond_tools(all_mcp_tools)
            tool_map = {t.name: t for t in bond_tools}

            def _phase_agent(*names: str):
                return build_bond_agent(llm, [tool_map[n] for n in names])

            # ------------------------------------------------------------------
            # Run 1: seller does not deliver -> clock advances -> buyer settles
            # ------------------------------------------------------------------
            before_nd = await _read_buyer_usdc(session)

            open_prompt = (
                f"Run Scene 1 (no-deliver) step 1 against the local demo seller at {base_url} "
                f"(starting buyer USDC balance: {before_nd:.2f} USDC).\n"
                "Execute these 2 tool calls in order and then stop:\n"
                f"1. Call bond_v2_quote with url='{base_url}'.\n"
                f"2. Call bond_v2_start with url='{base_url}' and input='Agent402 LangGraph demo: no-deliver'.\n"
                "3. Stop immediately after bond_v2_start returns the opened deal address."
            )
            step1a = await _phase_agent("bond_v2_quote", "bond_v2_start").ainvoke(
                {"messages": [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=open_prompt)]},
                config={"recursion_limit": recursion_limit},
            )
            events_1a = _extract_tool_events(step1a["messages"])

            quote_1 = next((e.payload for e in events_1a if e.name == "bond_v2_quote" and e.payload), None)
            start_1 = next(
                (e.payload for e in events_1a if e.name == "bond_v2_start" and e.payload and e.payload.get("deal")),
                None,
            )
            if not start_1 or start_1.get("result") != "opened":
                raise RuntimeError(f"Run 1 bond_v2_start did not open a deal: {start_1!r}")
            deal_1 = str(start_1["deal"])

            after_open_nd = await _read_buyer_usdc(session)

            precheck_prompt = (
                f"Run Scene 1 (no-deliver) step 2 for deal {deal_1} against {base_url}.\n"
                "Execute these 2 read/check tool calls ONCE in order and then stop (do NOT retry on not_delivered/refused — both are expected before the deadline):\n"
                f"1. Call bond_v2_result with url='{base_url}' and deal='{deal_1}'.\n"
                f"2. Call bond_v2_settle with deal='{deal_1}' to confirm early settlement is refused before deliver_by + grace.\n"
                "3. Stop immediately and state the two results."
            )
            step1_pre = await _phase_agent("bond_v2_result", "bond_v2_settle").ainvoke(
                {"messages": [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=precheck_prompt)]},
                config={"recursion_limit": recursion_limit},
            )
            events_1_pre = _extract_tool_events(step1_pre["messages"])
            res_check_1 = next((e.payload for e in events_1_pre if e.name == "bond_v2_result" and e.payload), None)
            early_settle_1 = next((e.payload for e in events_1_pre if e.name == "bond_v2_settle" and e.payload), None)

            # Harness advances the local Surfpool fork clock past deliver_by + grace
            fork_adv = await advance_clock_fn(base_url, deal_1)

            settle_prompt = (
                f"Scene 1 (no-deliver) settlement: deal {deal_1} was opened (buyer USDC moved "
                f"from {before_nd:.2f} USDC before open to {after_open_nd:.2f} USDC after open, delta {after_open_nd - before_nd:+.2f} USDC), "
                f"and the local fork clock has now been advanced past deliver_by + grace "
                f"(clock={fork_adv.get('clock')}, markDeadline={fork_adv.get('markDeadline')}).\n"
                "Execute these 2 tool calls ONCE in order and then stop:\n"
                f"1. Call bond_v2_settle with deal='{deal_1}' to settle SellerDefault and claim your deposit + seller bond.\n"
                "2. Call wallet_status to read the new final buyer USDC balance.\n"
                "3. Report the exact buyer USDC balance before open, after open, and the new final balance from wallet_status, plus the open and settle deltas."
            )
            step1b = await _phase_agent("bond_v2_settle", "wallet_status").ainvoke(
                {"messages": [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=settle_prompt)]},
                config={"recursion_limit": recursion_limit},
            )
            events_1b = _extract_tool_events(step1b["messages"])
            final_settle_1 = next((e.payload for e in reversed(events_1b) if e.name == "bond_v2_settle" and e.payload), None)
            after_settle_nd = await _read_buyer_usdc(session)

            no_deliver_res = NoDeliverSceneResult(
                deal=deal_1,
                before_usdc=before_nd,
                after_open_usdc=after_open_nd,
                after_settle_usdc=after_settle_nd,
                open_delta_usdc=after_open_nd - before_nd,
                settle_delta_usdc=after_settle_nd - after_open_nd,
                net_delta_usdc=after_settle_nd - before_nd,
                quote_result=str(quote_1.get("result")) if quote_1 else None,
                open_result=str(start_1.get("result")),
                result_check=str(res_check_1.get("result")) if res_check_1 else None,
                early_settle_result=str(early_settle_1.get("result")) if early_settle_1 else None,
                fork_advance=fork_adv,
                final_settle_result=str(final_settle_1.get("result")) if final_settle_1 else None,
                settle_tx=str(final_settle_1.get("transaction")) if final_settle_1 and final_settle_1.get("transaction") else None,
                tools_called=[e.name for e in events_1a + events_1_pre + events_1b],
                agent_summary=_final_ai_text(step1b["messages"]),
            )

            # ------------------------------------------------------------------
            # Run 2: seller delivers -> verify hash -> accept -> settle
            # ------------------------------------------------------------------
            before_del = await _read_buyer_usdc(session)
            open_del_prompt = (
                f"Run Scene 2 (delivered job) step 1 against the local demo seller at {base_url} "
                f"(starting buyer USDC balance: {before_del:.2f} USDC).\n"
                "Execute ONLY these 2 tool calls and then stop:\n"
                f"1. Call bond_v2_quote with url='{base_url}'.\n"
                f"2. Call bond_v2_start with url='{base_url}' and input='Agent402 LangGraph demo: delivered'.\n"
                "3. Stop immediately after bond_v2_start returns the deal address."
            )
            step2a = await _phase_agent("bond_v2_quote", "bond_v2_start").ainvoke(
                {"messages": [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=open_del_prompt)]},
                config={"recursion_limit": recursion_limit},
            )
            events_2a = _extract_tool_events(step2a["messages"])

            quote_2 = next((e.payload for e in events_2a if e.name == "bond_v2_quote" and e.payload), None)
            start_2 = next(
                (e.payload for e in events_2a if e.name == "bond_v2_start" and e.payload and e.payload.get("deal")),
                None,
            )
            if not start_2 or start_2.get("result") != "opened":
                raise RuntimeError(f"Run 2 bond_v2_start did not open a deal: {start_2!r}")
            deal_2 = str(start_2["deal"])

            settle_del_prompt = (
                f"Run Scene 2 (delivered job) step 2 for opened deal {deal_2} against {base_url} "
                f"(starting buyer USDC balance before open: {before_del:.2f} USDC).\n"
                "Execute these 4 tool calls ONCE in exact order and then stop:\n"
                f"1. Call bond_v2_result with url='{base_url}' and deal='{deal_2}' to verify the delivered work against the on-chain output hash.\n"
                f"2. ONLY if bond_v2_result returned result=='verified', call bond_v2_accept with url='{base_url}' and deal='{deal_2}'.\n"
                f"3. Call bond_v2_settle with deal='{deal_2}' to close the deal.\n"
                "4. Call wallet_status to read the final buyer USDC balance.\n"
                "5. Stop and report the verified work, starting balance before open, final balance from wallet_status, and net buyer USDC delta."
            )
            step2b = await _phase_agent("bond_v2_result", "bond_v2_accept", "bond_v2_settle", "wallet_status").ainvoke(
                {"messages": [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=settle_del_prompt)]},
                config={"recursion_limit": recursion_limit},
            )
            events_2b = _extract_tool_events(step2b["messages"])

            res_2 = next((e.payload for e in events_2b if e.name == "bond_v2_result" and e.payload), None)
            acc_2 = next((e.payload for e in events_2b if e.name == "bond_v2_accept" and e.payload), None)
            settle_2 = next((e.payload for e in reversed(events_2b) if e.name == "bond_v2_settle" and e.payload), None)
            after_settle_del = await _read_buyer_usdc(session)

            delivered_res = DeliveredSceneResult(
                deal=deal_2,
                before_usdc=before_del,
                after_settle_usdc=after_settle_del,
                net_delta_usdc=after_settle_del - before_del,
                quote_result=str(quote_2.get("result")) if quote_2 else None,
                open_result=str(start_2.get("result")),
                result_status=str(res_2.get("result")) if res_2 else None,
                delivered_work=str(res_2.get("work")) if res_2 and res_2.get("work") is not None else None,
                accept_result=str(acc_2.get("result")) if acc_2 else None,
                settle_result=str(settle_2.get("result")) if settle_2 else None,
                accept_tx=str(acc_2.get("transaction")) if acc_2 and acc_2.get("transaction") else None,
                settle_tx=str(settle_2.get("transaction")) if settle_2 and settle_2.get("transaction") else None,
                tools_called=[e.name for e in events_2a + events_2b],
                agent_summary=_final_ai_text(step2b["messages"]),
            )

            return DemoRunReport(
                seller_url=base_url,
                model_name=model_name,
                no_deliver=no_deliver_res,
                delivered=delivered_res,
            )
