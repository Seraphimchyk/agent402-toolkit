"""Single-agent LangGraph Bond v2 MCP example with pure goal-level prompts.

Runs one compiled LangGraph agent bound to all six `@agent402-dev/pay-mcp` Bond v2
tools (`wallet_status`, `bond_v2_quote`, `bond_v2_start`, `bond_v2_result`,
`bond_v2_accept`, `bond_v2_settle`) over a single persistent stdio MCP session
against `packages/pay-mcp/examples/bond-v2-demo/demo.ts --serve` on a local
Surfpool mainnet fork:

  1. `no-deliver` (seller defaults): the agent inspects its wallet and seller
     terms, opens a deal with input containing `no-deliver` (-0.20 USDC),
     observes non-delivery and pre-deadline settlement refusal, pauses while the
     harness advances the local fork clock via `POST /fork/advance`, then in the
     continued conversation settles `SellerDefault` (+0.70 USDC, net +0.50 USDC).
  2. `delivered` (normal path): in a single invocation on the same agent and
     `--serve` session, the agent inspects its wallet and seller terms, opens a
     job, verifies the delivered output against the seller's on-chain hash,
     accepts and settles the deal, and checks its final balance (net -2.50 USDC).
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
    "You are an autonomous buyer agent transacting with a bonded seller on a local "
    "Solana mainnet fork. Choose whichever available tools and order accomplish the "
    "user's goal safely and accurately. Always pass the seller's bare base URL exactly "
    "as given by the user with no path suffix, because the tools append endpoint paths "
    "automatically. Always include every required parameter in a tool's schema (for "
    "example, pass both the seller base URL and the verbatim deal address whenever a "
    "tool requires both). Copy deal addresses verbatim from tool responses without "
    "altering any characters. Invoke only one tool per turn and wait for its real JSON "
    "response before deciding the next call, because later actions depend on live deal "
    "addresses, hashes, and updated wallet balances returned by earlier calls. Never "
    "fabricate balances, deal addresses, outputs, or transaction signatures. Settlement "
    "responses only return a transaction signature and never your updated balance, so "
    "after any final settlement completes you must read your live wallet balance again "
    "(never reuse an earlier balance from earlier in the conversation) before writing "
    "your final summary. Only "
    "accept and pay for delivered work after verifying that it matches the seller's "
    "on-chain output hash. When a tool reports non-delivery or a pre-deadline "
    "settlement refusal, treat that as an expected result and do not retry it in a "
    "loop. Always compute exact net USDC changes as final balance minus starting "
    "balance."
)


POST_SETTLE_BALANCE_FOLLOWUP = (
    "On-chain settlement completed, but you have not queried your live wallet "
    "after settlement finished, so any post-settlement figure in your draft "
    "was only an estimate that omitted the forfeited bond payout. Read your "
    "current live wallet balance now and give an updated summary with your "
    "starting, post-open, and actual post-settlement buyer USDC balances, the "
    "settlement payout delta, overall net USDC change, and the settlement "
    "transaction signature."
)

POST_DELIVERED_SETTLE_FOLLOWUP = (
    "On-chain settlement completed, but you have not queried your live wallet "
    "after settlement finished. Read your current live wallet balance now and "
    "give an updated summary with the verified work, your starting and actual "
    "final buyer USDC balances, the exact total net USDC change, and the "
    "transaction signatures."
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
            f"=== Agent402 Bond v2 Python LangGraph Demo ({self.model_name}) ===",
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


def build_bond_agent(
    llm: BaseChatModel,
    tools: list[BaseTool],
    *,
    on_tool_event: Callable[[ToolEvent], None] | None = None,
):
    """Compile one LangGraph agent bound to all Bond v2 MCP tools (unforced tool_choice).

    Tool calls emitted in the same assistant turn are executed sequentially in the
    order chosen by the model so dependent on-chain reads and writes do not race.
    Expected negative MCP responses marked with `isError=True` (such as
    `not_delivered` or pre-deadline `refused`) are unwrapped cleanly to their JSON
    payload rather than obscuring the structured result.
    """
    bound_llm = llm.bind_tools(tools)
    tools_by_name = {t.name: t for t in tools}

    async def call_model(state: MessagesState) -> dict[str, list[BaseMessage]]:
        response = await bound_llm.ainvoke(state["messages"])
        return {"messages": [response]}

    async def run_tools_sequentially(state: MessagesState) -> dict[str, list[BaseMessage]]:
        messages = state["messages"]
        last = messages[-1]

        # Stateless per-turn duplicate-refusal guard (reset automatically on each new
        # HumanMessage, e.g. after POST /fork/advance): not an order fence — all six
        # tools remain callable in any order, only identical repeated calls that
        # already returned `refused` or `not_delivered` while the fork clock is frozen
        # short-circuit cleanly.
        last_human_idx = -1
        for idx in range(len(messages) - 1, -1, -1):
            if isinstance(messages[idx], HumanMessage):
                last_human_idx = idx
                break
        turn_prefix = messages[last_human_idx + 1 : -1]
        prior_refusals: dict[tuple[str, str], str] = {}
        for ev in _extract_tool_events(turn_prefix):
            if ev.payload and ev.payload.get("result") in ("refused", "not_delivered"):
                sig = (ev.name, json.dumps(ev.args, sort_keys=True, default=str))
                prior_refusals[sig] = str(ev.payload["result"])

        outputs: list[BaseMessage] = []
        for tc in getattr(last, "tool_calls", None) or []:
            name = str(tc.get("name") or "")
            args = dict(tc.get("args") or {})
            tc_id = str(tc.get("id") or "")
            sig = (name, json.dumps(args, sort_keys=True, default=str))
            if sig in prior_refusals:
                prev_res = prior_refusals[sig]
                content = json.dumps(
                    {
                        "result": prev_res,
                        "reasons": [
                            "Already returned this refusal while the local fork clock is frozen "
                            "during this pre-advance turn; repeating this identical call before "
                            "the clock advances cannot change the result, so reply in plain text "
                            "for this turn and wait for the caller to advance the fork clock."
                        ],
                    }
                )
                outputs.append(ToolMessage(content=content, tool_call_id=tc_id, name=name))
                continue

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
                        if parsed is not None:
                            content = json.dumps(parsed)
                        else:
                            texts = [
                                item["text"]
                                for item in raw
                                if isinstance(item, dict) and isinstance(item.get("text"), str)
                            ]
                            content = "\n".join(texts) if texts else json.dumps(raw, default=str)
                    else:
                        content = json.dumps(raw, default=str)
                except Exception as exc:  # noqa: BLE001
                    err_text = str(exc)
                    unwrapped = parse_tool_json(err_text)
                    if unwrapped is None:
                        start_idx, end_idx = err_text.find("{"), err_text.rfind("}")
                        if start_idx != -1 and end_idx > start_idx:
                            unwrapped = parse_tool_json(err_text[start_idx : end_idx + 1])
                    content = json.dumps(unwrapped) if unwrapped is not None else json.dumps({"error": err_text})
            parsed_content = parse_tool_json(content)
            if parsed_content and parsed_content.get("result") in ("refused", "not_delivered"):
                prior_refusals[sig] = str(parsed_content["result"])
            if on_tool_event is not None:
                on_tool_event(
                    ToolEvent(
                        name=name,
                        args=args,
                        payload=parsed_content,
                        raw_content=content,
                    )
                )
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


def _has_wallet_read_after_final_settle(events: list[ToolEvent]) -> bool:
    """Return True iff the agent queried its live wallet after a `done` settlement."""
    last_done_idx = -1
    for idx, ev in enumerate(events):
        if ev.name == "bond_v2_settle" and ev.payload and ev.payload.get("result") == "done":
            last_done_idx = idx
    if last_done_idx == -1:
        return False
    return any(ev.name == "wallet_status" for ev in events[last_done_idx + 1 :])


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
    recursion_limit: int = 30,
    on_tool_event: Callable[[ToolEvent], None] | None = None,
) -> DemoRunReport:
    """Execute both Bond v2 scenes (`no-deliver` and `delivered`) with one all-tools agent."""
    base_url = assert_loopback_url(seller_url, label="demo seller URL")

    async with stdio_client(mcp_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            all_mcp_tools = await load_mcp_tools(session)
            bond_tools = _select_bond_tools(all_mcp_tools)
            agent = build_bond_agent(llm, bond_tools, on_tool_event=on_tool_event)

            # ------------------------------------------------------------------
            # Run 1: seller does not deliver -> clock advances -> buyer settles
            # Same single all-tools agent and continued conversation history.
            # ------------------------------------------------------------------
            before_nd = await _read_buyer_usdc(session)

            open_goal = (
                f"Buy a bonded job from the local demo seller at {base_url} using the exact "
                "job input 'Agent402 LangGraph demo: no-deliver'. Start by checking your "
                "wallet balance and reviewing the seller's quote terms, then open the deal "
                "with that input, check whether the seller delivered any work, and attempt "
                "to settle once before the deadline passes so premature refusal is shown. "
                "Do not try to accept undelivered work, and remember the local fork clock "
                "is frozen during your turn: as soon as premature settlement is refused "
                "once, do not call any more tools and reply immediately in plain text with "
                "the opened deal address, your starting balance, and current status so the "
                "harness can advance the fork clock."
            )
            turn1 = await agent.ainvoke(
                {"messages": [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=open_goal)]},
                config={"recursion_limit": recursion_limit},
            )
            events_1a = _extract_tool_events(turn1["messages"])

            quote_1 = next((e.payload for e in events_1a if e.name == "bond_v2_quote" and e.payload), None)
            start_1 = next(
                (
                    e.payload
                    for e in events_1a
                    if e.name == "bond_v2_start" and e.payload and e.payload.get("deal")
                ),
                None,
            )
            if not start_1 or start_1.get("result") != "opened":
                trace = [(e.name, e.args, e.payload or e.raw_content[:160]) for e in events_1a]
                raise RuntimeError(
                    f"Run 1 did not open a deal: {start_1!r}; tools={trace!r}; "
                    f"final_ai={_final_ai_text(turn1['messages'])!r}"
                )
            deal_1 = str(start_1["deal"])

            after_open_nd = await _read_buyer_usdc(session)
            res_check_1 = next(
                (e.payload for e in events_1a if e.name == "bond_v2_result" and e.payload),
                None,
            )
            early_settle_1 = next(
                (e.payload for e in events_1a if e.name == "bond_v2_settle" and e.payload),
                None,
            )

            # Harness moves the local Surfpool fork clock past deliver_by + grace
            fork_adv = await advance_clock_fn(base_url, deal_1)

            settle_goal = (
                f"The local fork clock has now been moved past the delivery deadline and "
                f"grace period (chain clock {fork_adv.get('clock')}, deadline "
                f"{fork_adv.get('markDeadline')}). Your buyer USDC balance was {before_nd:.2f} "
                f"USDC before opening and {after_open_nd:.2f} USDC after opening. Now settle "
                "the defaulted deal to recover your buyer deposit plus the seller's non-zero "
                "forfeited bond. Because the seller's forfeited bond makes your post-settlement "
                "balance higher than your original starting balance—and settlement responses "
                "only return a transaction signature without any balance—you cannot infer the "
                "post-settlement amount from earlier numbers and must query your live wallet "
                "after settlement completes before writing your summary. Finally report your "
                "buyer USDC balance before opening, after opening, and your newly read "
                "post-settlement balance along with the exact open delta, settlement delta, "
                "net change, and settlement transaction signature."
            )
            turn2 = await agent.ainvoke(
                {"messages": turn1["messages"] + [HumanMessage(content=settle_goal)]},
                config={"recursion_limit": recursion_limit},
            )
            events_1b = _extract_tool_events(turn2["messages"][len(turn1["messages"]) :])
            final_settle_1 = next(
                (e.payload for e in reversed(events_1b) if e.name == "bond_v2_settle" and e.payload),
                None,
            )
            if (
                final_settle_1
                and final_settle_1.get("result") == "done"
                and not _has_wallet_read_after_final_settle(events_1b)
            ):
                turn2 = await agent.ainvoke(
                    {"messages": turn2["messages"] + [HumanMessage(content=POST_SETTLE_BALANCE_FOLLOWUP)]},
                    config={"recursion_limit": recursion_limit},
                )
                events_1b = _extract_tool_events(turn2["messages"][len(turn1["messages"]) :])
                final_settle_1 = next(
                    (e.payload for e in reversed(events_1b) if e.name == "bond_v2_settle" and e.payload),
                    None,
                )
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
                settle_tx=(
                    str(final_settle_1.get("transaction"))
                    if final_settle_1 and final_settle_1.get("transaction")
                    else None
                ),
                tools_called=[e.name for e in events_1a + events_1b],
                agent_summary=_final_ai_text(turn2["messages"]),
            )

            # ------------------------------------------------------------------
            # Run 2: seller delivers -> verify hash -> accept -> settle
            # Single invocation on the same all-tools agent and --serve session.
            # ------------------------------------------------------------------
            before_del = await _read_buyer_usdc(session)
            delivered_goal = (
                f"In this same local demo session, buy a second bonded job from {base_url} "
                "using the exact job input 'Agent402 LangGraph demo: delivered'. Start by "
                "checking your current wallet balance and reviewing the seller's quote terms, "
                "then open the deal, fetch and verify the delivered work against the seller's "
                "on-chain output hash before accepting and paying the remaining balance, "
                "settle and close out the deal, and finally check your updated wallet balance. "
                "Report the verified work, your starting and final buyer USDC balances, the "
                "exact total net USDC change (final minus starting, covering both the opening "
                "deposit and the acceptance balance), and the transaction signatures."
            )
            run2 = await agent.ainvoke(
                {"messages": [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=delivered_goal)]},
                config={"recursion_limit": recursion_limit},
            )
            events_2 = _extract_tool_events(run2["messages"])

            quote_2 = next((e.payload for e in events_2 if e.name == "bond_v2_quote" and e.payload), None)
            start_2 = next(
                (
                    e.payload
                    for e in events_2
                    if e.name == "bond_v2_start" and e.payload and e.payload.get("deal")
                ),
                None,
            )
            if not start_2 or start_2.get("result") != "opened":
                trace = [(e.name, e.args, e.payload or e.raw_content[:160]) for e in events_2]
                raise RuntimeError(
                    f"Run 2 did not open a deal: {start_2!r}; tools={trace!r}; "
                    f"final_ai={_final_ai_text(run2['messages'])!r}"
                )
            deal_2 = str(start_2["deal"])

            res_2 = next(
                (
                    e.payload
                    for e in events_2
                    if e.name == "bond_v2_result" and e.payload and e.payload.get("result") == "verified"
                ),
                next((e.payload for e in reversed(events_2) if e.name == "bond_v2_result" and e.payload), None),
            )
            acc_2 = next(
                (
                    e.payload
                    for e in events_2
                    if e.name == "bond_v2_accept" and e.payload and e.payload.get("result") == "accepted"
                ),
                next((e.payload for e in reversed(events_2) if e.name == "bond_v2_accept" and e.payload), None),
            )
            settle_2 = next(
                (e.payload for e in reversed(events_2) if e.name == "bond_v2_settle" and e.payload),
                None,
            )
            if (
                settle_2
                and settle_2.get("result") == "done"
                and not _has_wallet_read_after_final_settle(events_2)
            ):
                run2 = await agent.ainvoke(
                    {"messages": run2["messages"] + [HumanMessage(content=POST_DELIVERED_SETTLE_FOLLOWUP)]},
                    config={"recursion_limit": recursion_limit},
                )
                events_2 = _extract_tool_events(run2["messages"])
                settle_2 = next(
                    (e.payload for e in reversed(events_2) if e.name == "bond_v2_settle" and e.payload),
                    None,
                )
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
                accept_tx=(
                    str(acc_2.get("transaction"))
                    if acc_2 and acc_2.get("transaction")
                    else None
                ),
                settle_tx=(
                    str(settle_2.get("transaction"))
                    if settle_2 and settle_2.get("transaction")
                    else None
                ),
                tools_called=[e.name for e in events_2],
                agent_summary=_final_ai_text(run2["messages"]),
            )

            return DemoRunReport(
                seller_url=base_url,
                model_name=model_name,
                no_deliver=no_deliver_res,
                delivered=delivered_res,
            )
