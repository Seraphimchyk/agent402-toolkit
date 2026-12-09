# Python LangGraph Bond v2 agent example (over MCP on a local fork)

A runnable **Python LangGraph** example where **one single agent** with **all
six** `@agent402-dev/pay-mcp` Bond v2 tools bound (`wallet_status`,
`bond_v2_quote`, `bond_v2_start`, `bond_v2_result`, `bond_v2_accept`,
`bond_v2_settle`) receives pure goal-level prompts (no per-phase tool
subsetting, no tool names or numbered steps in prompts) and drives both
outcomes over one stdio MCP session against a local Surfpool mainnet fork:

1. **`no-deliver` (seller defaults):** the agent checks its balance and seller
   terms, opens a deal with input containing `no-deliver` (buyer USDC `-0.20`),
   checks delivery (`not_delivered`) and observes pre-deadline settlement
   refusal (`refused`). The harness then advances the local fork clock past
   `deliver_by + grace` via `POST /fork/advance`, and in the continued
   conversation the same agent settles `SellerDefault` to recover its `0.20`
   USDC deposit plus the seller's `0.50` USDC bond (`+0.70` USDC at settle,
   net `+0.50` USDC).
2. **`delivered` (normal path):** in a single invocation on the same all-tools
   agent and `--serve` session, the agent checks its balance and quote, opens a
   job, verifies the delivered output against the seller's on-chain hash
   (`verified`), accepts and pays the remaining balance (`accepted`), settles
   and closes the deal (`done`), and checks its final balance (buyer net `-2.50`
   USDC).

## Safety guards

- **Local fork only (no mainnet mode):** `guards.py` refuses any non-loopback
  `X402_RPC_URL` or demo seller URL (only `http://127.0.0.1`, `localhost`, or
  `::1` are accepted).
- **Throwaway wallets only:** uses the `mcp-config.json` and temp-folder key
  created by `packages/pay-mcp/examples/bond-v2-demo/demo.ts --serve`, refuses
  key files inside the repository, and never reads or copies the keypair file.
- **Local-fork-only auto-confirm:** passes `command`, `args`, and every `env`
  variable from `demo.ts --serve` unchanged, adding
  `X402_BOND_CONFIRM_ABOVE_USD=3` **strictly after** verifying `X402_RPC_URL`
  is loopback (for MCP hosts without interactive elicitation, as documented in
  `packages/pay-mcp/examples/bond-v2-demo/README.md`).

## Prerequisites

- Node.js 20+
- [Surfpool](https://solana.com/docs/tools/surfpool/toolchain/getting-started)
  (tested with `surfpool 1.9.0`)
- Python 3.11+
- Any tool-calling LLM:
  - Hosted OpenAI-compatible API (`OPENAI_API_KEY`, default `gpt-4o-mini`), **or**
  - Local Ollama with no API keys/secrets (set `OLLAMA_CONTEXT_LENGTH=16384` so
    Ollama's default 4096-token window does not silently truncate multi-turn MCP
    tool histories; tested with `qwen3:8b`, and `qwen2.5:7b` also works)

## Install (from a fresh clone)

```sh
git clone https://github.com/agent402-dev/agent402-toolkit
cd agent402-toolkit
npm install
cd examples/python-langgraph-bond-agent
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

**Terminal 3 — single-agent LangGraph run (both scenes in one session):**

Hosted OpenAI model:

```sh
cd examples/python-langgraph-bond-agent
. .venv/bin/activate
export OPENAI_API_KEY="sk-..."
python main.py --mcp-config /tmp/bond-v2-demo-XXXX/mcp-config.json
```

Local Ollama model (zero API keys / secrets):

```sh
# In another shell: OLLAMA_CONTEXT_LENGTH=16384 ollama serve && ollama pull qwen3:8b
cd examples/python-langgraph-bond-agent
. .venv/bin/activate
python main.py \
  --mcp-config /tmp/bond-v2-demo-XXXX/mcp-config.json \
  --base-url http://127.0.0.1:11434/v1 \
  --model qwen3:8b
```

When all 10 verification checks pass (`-0.20` open, `refused` pre-deadline,
`+0.70` settle / `done`, and accurate agent summary in Run 1; `verified`,
`accepted`, `done`, `-2.50` net, and accurate agent summary in Run 2), the
script prints `all checks passed` and exits `0`.

## Automated offline tests (real stdio MCP + LangGraph graph)

Verifies all loopback/keypair guards, config loading, USDC parsing, prompt
constraints (all 6 tools bound on every LLM call; zero tool names or numbered
step lists in prompts), and runs the single all-tools LangGraph agent
end-to-end against a real stdio MCP mock server and local HTTP `/fork/advance`
endpoint (no Surfpool or LLM key needed):

```sh
cd examples/python-langgraph-bond-agent
. .venv/bin/activate
pytest -v
```

## Files

- `guards.py` — strict loopback RPC / seller URL / temp-keypair guards and `mcp-config.json` loader.
- `harness.py` — `POST /fork/advance` helper and `@agent402-dev/pay-mcp` `wallet_status` USDC parser.
- `agent.py` — single all-tools LangGraph `StateGraph` with sequential tool execution and pure goal-level prompts.
- `main.py` — CLI runner with version header, structured report, and 10/10 verification checks.
- `requirements.txt` — pinned Python package versions.
- `tests/` — unit + end-to-end stdio MCP integration tests.

## Versions

- Python `3.11.2`, Node.js `v22.23.5`, Surfpool `1.9.0`
- `langgraph==1.2.25`, `langchain-core==1.9.2`, `langchain-mcp-adapters==0.3.2`, `langchain-openai==1.8.8`
- `mcp==1.30.0`, `httpx==0.29.0`, `pytest==9.2.0`, `pytest-asyncio==1.5.0`
- Tested live locally with `qwen3:8b` on Ollama `0.40.21` (`OLLAMA_CONTEXT_LENGTH=16384`, `reasoning_effort=none`, zero secrets; `qwen2.5:7b` also works)
