# LangGraph Bond v2 agent example (over MCP on a local fork)

A runnable **LangGraph** (Python) example where an agent uses the real
`@agent402-dev/pay-mcp` Bond v2 tools over **stdio MCP** against a local
Surfpool fork of Solana mainnet — covering both outcomes in one session:

1. **`no-deliver` (seller defaults):** the agent quotes, opens a deal with
   input containing `no-deliver` (buyer USDC `-0.2`), checks delivery
   (`not_delivered`) and verifies early `bond_v2_settle` is `refused`. The
   harness then moves the local fork clock past `deliver_by + grace` via
   `POST /fork/advance`, and the agent calls `bond_v2_settle` to recover its
   `0.2` USDC deposit **plus** the seller's `0.5` USDC bond (`+0.7` USDC at
   settle, net `+0.5` USDC).
2. **`delivered` (normal path):** in the same `--serve` session, the agent
   quotes and opens a normal job, calls `bond_v2_result` to verify the
   delivered work against the seller's on-chain output hash (`verified`),
   calls `bond_v2_accept` to pay the remaining balance, and closes the deal
   with `bond_v2_settle` (buyer net `-2.5` USDC).

## Safety guards

- **Local fork only (no mainnet mode):** `guards.py` refuses any non-loopback
  `X402_RPC_URL` or demo seller URL (only `http://127.0.0.1`, `localhost`, or
  `::1` are accepted).
- **Throwaway wallets only:** uses the `mcp-config.json` and temp-folder key
  created by `packages/pay-mcp/examples/bond-v2-demo/demo.ts --serve` and
  refuses key files inside the repository. Nothing is copied or committed.
- **Unmodified demo env:** passes `command`, `args`, and every `env` value
  from `demo.ts --serve` unchanged, setting `X402_BOND_CONFIRM_ABOVE_USD=3`
  strictly after verifying `X402_RPC_URL` is loopback (for MCP clients without
  interactive elicitation, as documented in `bond-v2-demo/README.md`).

## Prerequisites

- Node.js 20+ and `npm install` at the repository root
- [Surfpool](https://solana.com/docs/tools/surfpool/toolchain/getting-started)
  (tested with 1.7.0)
- Python 3.11+
- Any tool-calling LLM: OpenAI (`OPENAI_API_KEY`, default `gpt-4o-mini`) or a
  local OpenAI-compatible server such as Ollama
  (`--base-url http://127.0.0.1:11434/v1 --model qwen2.5:7b`)

## Install

From the repository root:

```sh
npm install
cd examples/langgraph-bond-agent
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Run (3 terminals)

**Terminal 1 — local Solana mainnet fork:**

```sh
surfpool start --network mainnet --no-tui
```

**Terminal 2 — local Bond v2 demo seller + throwaway fork wallets:**

```sh
npx tsx packages/pay-mcp/examples/bond-v2-demo/demo.ts --serve
```

Copy the printed temp config path (e.g. `/tmp/bond-v2-demo-XXXX/mcp-config.json`).

**Terminal 3 — LangGraph agent (both scenes in one session):**

```sh
cd examples/langgraph-bond-agent
. .venv/bin/activate
export OPENAI_API_KEY="sk-..."   # or omit and pass --base-url http://127.0.0.1:11434/v1 --model qwen2.5:7b
python main.py --mcp-config /tmp/bond-v2-demo-XXXX/mcp-config.json
```

When all balances and outcomes match (`-0.2` / `+0.7` for `no-deliver`, `-2.5`
for `delivered`), the script prints `all checks passed` and exits `0`.

## Automated tests (offline, real stdio MCP + LangGraph graph)

The test suite verifies all local-fork guards, config parsing, balance parsing,
and runs the full LangGraph `StateGraph` end-to-end against a real stdio MCP
mock server and local HTTP `/fork/advance` endpoint (no Surfpool or LLM key
needed):

```sh
cd examples/langgraph-bond-agent
. .venv/bin/activate
pytest -v
```

## Files

- `guards.py` — strict loopback RPC / seller URL / temp-keypair guards and `mcp-config.json` loader.
- `harness.py` — `POST /fork/advance` helper and `@agent402-dev/pay-mcp` `wallet_status` USDC parser.
- `agent.py` — LangGraph `StateGraph` (`ToolNode` + `tools_condition`) orchestrating both scenes over one stdio MCP session.
- `main.py` — CLI runner with version header, structured report, and balance invariant assertions.
- `requirements.txt` — pinned Python package versions.
- `tests/` — unit + end-to-end stdio MCP integration tests.

## Versions

- Python `3.11.2`, Node.js `v22.23.5`, Surfpool `1.9.0`
- `langgraph==1.2.25`, `langchain-core==1.9.2`, `langchain-mcp-adapters==0.3.2`, `langchain-openai==1.8.8`
- `mcp==1.30.0`, `httpx==0.29.0`, `pytest==9.2.0`, `pytest-asyncio==1.5.0`
- Tested live against Ollama `0.40.21` (`qwen2.5:3b`) on a local Surfpool mainnet fork
