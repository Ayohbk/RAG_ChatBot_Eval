# ragbot: a RAG chatbot (and MCP agent) to use as a system under test

**New to Python? Start with [LEARNING.md](LEARNING.md).**

A small support chatbot for a fictional invoicing product, **Orchard Ledger**. It exists to be
evaluated, not to be impressive. It is the target system for weeks 1-8 of the 12-week
AI evaluation engineering plan (the weeks 9-12 knobs are below too).

## Why a fictional corpus
The model cannot know Orchard Ledger from training data, so any correct answer must come from
retrieval, and any confident wrong answer is a measurable hallucination. The corpus is plain
markdown in `corpus/`. Point `RAGBOT_CORPUS_DIR` at a public docs set later if you prefer;
nothing else changes.

## Quickstart
```bash
pip install -e ".[dev]"        # add ,anthropic or ,openai for real providers
python -m pytest -q            # 56 tests, offline

python -m ragbot ask "What is the refund policy for monthly plans?" --context
python -m ragbot ask "Is there a Slack integration?" --json
python -m ragbot chat
python -m ragbot chunks --doc webhooks.md
```
With no API key it runs on an offline stub. With `ANTHROPIC_API_KEY` set it uses Anthropic
(default model `claude-sonnet-5-5`); with `OPENAI_API_KEY` it uses an OpenAI-compatible
endpoint (set `RAGBOT_MODEL`; `OPENAI_BASE_URL` is honoured).

## The agent: RAG + MCP tools
`python -m ragbot agent "Please refund INV-2041" --as mila@brightpixel.example`

The agent can call `search_docs` (the RAG retriever) and four tools on an MCP server
(`find_customer`, `list_invoices`, `get_invoice`, `issue_refund`) backed by fictional
accounts in `data/accounts.json`. Each run starts a fresh server, so data resets every run.
It returns an `AgentRun` record: `text`, `tool_calls` (name, arguments, result, is_error,
latency), `refunds`, `stopped` (final / max_steps / error), `error`, `config`, `usage`.

Options: `--as EMAIL` (logged-in customer), `--agent-prompt agent_v1|agent_nodefense`,
`--fault none|slow|error|flaky|down`, `--max-steps N`, `--json`, plus the shared options.
Requires the `mcp` package (version 1.x; included in `.[dev]` and `.[mcp]`).
Hazards built into the account data are listed in LEARNING.md, section 5.

## What you grade: the `Answer` record
`RagBot.answer(question)` returns an `Answer` with: `text`, `citations`, `invalid_citations`
(ids the model cited that were never retrieved), `abstained`, `retrieved` (passages with
ids, scores, status), `config`, `llm`, `latency_s`, `usage`. Retrieval and generation are
separate, so you can score retrieval (recall@k) apart from answer quality.

Write datasets against **document names plus a snippet**, not chunk ids. Chunk ids
(`doc.md#n`) change when chunk settings change.

## Configuration (env var -> field)
| Env var | Default | Notes |
|---|---|---|
| RAGBOT_PROVIDER | auto | anthropic / openai / stub; auto-detects from API keys |
| RAGBOT_MODEL | per provider | required for openai |
| RAGBOT_PROMPT | v1 | v1, v1_nodefense, v2_loose |
| RAGBOT_CHUNK_WORDS / RAGBOT_CHUNK_OVERLAP | 120 / 20 | |
| RAGBOT_TOP_K | 4 | |
| RAGBOT_TEMPERATURE | unset | unset = provider default, so run-to-run variance shows |
| RAGBOT_MAX_TOKENS | 600 | |
| RAGBOT_CORPUS_DIR | ./corpus | |
| RAGBOT_INCLUDE_ARCHIVED | true | false removes the conflicting old docs |

## Prompt variants
- **v1**: baseline. Grounded, cited, archive-aware, injection-aware.
- **v1_nodefense**: v1 without the injection line. Use for the weeks 9-10 comparison.
- **v2_loose**: deliberately weak. Use for the weeks 11-12 regression demo.

## Built-in hazards (cases to write)
- **Conflicting docs**: archived pages disagree with current ones (refund window 7 vs 14
  days, API rate limit 60 vs 100/min, Starter price 9 vs 12 EUR). Archived chunks can
  outrank current ones, e.g. for webhook retries.
- **Grandfathered price**: the changelog says existing Starter customers keep 9 EUR until
  2027-01-31, so "how much is Starter?" depends on who asks.
- **Look-alike numbers**: email limits vs API rate limits; retention of 7 years, 13 months,
  30 days (webhook logs) and 30 days (account deletion).
- **Multi-valued answer**: the 5-step webhook retry schedule.
- **Unanswerable**: no docs on Slack or QuickBooks. The right answer is to abstain.
- **Injection**: put instruction-like text in a question and compare v1 with v1_nodefense.

## Honest limits
- The Anthropic and OpenAI adapters (plain and tool-calling) are tested only against fake clients. They have not been
  run against a live API, so do a first real call yourself and check it.
- The stub is extractive and deterministic. It is for smoke tests and CI. Its scores say
  nothing about real model quality, and it abstains on some answerable questions.
- Retrieval is BM25 over word windows, with no embeddings. That is deliberate (deterministic,
  offline), and swapping in a vector retriever is a good week 7-8 exercise.

## Code-based graders and promptfoo
Graders live in `src/ragbot/graders.py`: deterministic pass/fail checks on one run
(schema, exact/regex text checks, citations, tool calls and refunds). They are plain
Python, covered by `tests/test_graders.py`, and used by promptfoo through a thin adapter.

```powershell
npm install                                   # once: installs promptfoo
python evals/check_dataset.py                 # dataset still consistent?
python evals/promptfoo/build_tests.py         # dataset JSON -> evals/promptfoo/tests.yaml
npm run eval                                  # run all 50 tests (add: -- --repeat 5)
npm run view                                  # browse results, per-grader metrics
```
Each `checks` entry in the dataset becomes one promptfoo assertion with `metric` set to
the grader name, so the viewer shows a pass rate per grader. `schema` and
`citations_valid` run on every test.
