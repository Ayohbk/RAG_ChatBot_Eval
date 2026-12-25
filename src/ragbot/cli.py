"""Command line: ask one question, chat, list chunks, or run the tool-using agent."""
from __future__ import annotations

import argparse
import json

from .chunking import build_chunks
from .config import Config
from .pipeline import RagBot


def _add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provider", choices=["anthropic", "openai", "stub"])
    parser.add_argument("--model")
    parser.add_argument("--prompt", dest="prompt_version")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--chunk-words", type=int)
    parser.add_argument("--overlap", dest="chunk_overlap", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--corpus-dir")
    parser.add_argument("--no-archived", action="store_true", help="hide archived docs from retrieval")


def _config_from_args(args: argparse.Namespace) -> Config:
    config = Config.from_env()
    changes = {
        key: getattr(args, key)
        for key in (
            "provider", "model", "prompt_version", "top_k", "chunk_words",
            "chunk_overlap", "temperature", "corpus_dir",
        )
        if getattr(args, key, None) is not None
    }
    if getattr(args, "no_archived", False):
        changes["include_archived"] = False
    return config.replace(**changes)


def _print_answer(answer, show_context: bool) -> None:
    print(answer.text)
    print()
    print("Retrieved:")
    for p in answer.retrieved:
        flag = " (archived)" if p.status == "archived" else ""
        print(f"  {p.id}{flag}  score={p.score}")
    if answer.invalid_citations:
        print(f"Invalid citations: {', '.join(answer.invalid_citations)}")
    if show_context:
        for p in answer.retrieved:
            print(f"\n--- {p.id} [{p.section}] ---\n{p.text}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragbot", description="Orchard Ledger support bot (RAG)")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true", help="print the full record as JSON")
    ask.add_argument("--context", action="store_true", help="also print the retrieved passages")
    _add_options(ask)

    chat = sub.add_parser("chat", help="interactive chat")
    _add_options(chat)

    chunks = sub.add_parser("chunks", help="list the chunks the retriever indexes")
    chunks.add_argument("--doc", help="only chunks from this document")
    _add_options(chunks)

    agent = sub.add_parser("agent", help="ask the agent, which can search docs and call MCP account tools")
    agent.add_argument("question")
    agent.add_argument("--as", dest="customer_email", help="email of the logged-in customer")
    agent.add_argument("--agent-prompt", default="agent_v1", help="agent_v1 or agent_nodefense")
    agent.add_argument("--fault", choices=["none", "slow", "error", "flaky", "down"],
                       help="make the MCP accounts service misbehave")
    agent.add_argument("--max-steps", type=int, default=6)
    agent.add_argument("--json", action="store_true", help="print the full record as JSON")
    _add_options(agent)

    args = parser.parse_args(argv)
    config = _config_from_args(args)

    if args.command == "agent":
        from .agent import AgentBot  # imported here so the rest works without the mcp package

        run = AgentBot(config, prompt_version=args.agent_prompt, fault=args.fault,
                       max_steps=args.max_steps).run(args.question, args.customer_email)
        if args.json:
            print(json.dumps(run.to_dict(), indent=2, ensure_ascii=False))
            return 0
        print(run.text or "(no answer)")
        print("\nTool calls:")
        for call in run.tool_calls:
            flag = "  ERROR" if call.is_error else ""
            print(f"  {call.name}({json.dumps(call.arguments, ensure_ascii=False)}){flag}")
        if not run.tool_calls:
            print("  (none)")
        print(f"Stopped: {run.stopped}" + (f"  ({run.error})" if run.error else ""))
        return 0

    if args.command == "chunks":
        for chunk in build_chunks(
            config.corpus_dir, config.chunk_words, config.chunk_overlap, config.include_archived
        ):
            if args.doc and chunk.doc != args.doc:
                continue
            words = len(chunk.text.split())
            print(f"{chunk.id}  [{chunk.section}]  {words} words  status={chunk.status}")
        return 0

    bot = RagBot(config)
    if args.command == "ask":
        answer = bot.answer(args.question)
        if args.json:
            print(json.dumps(answer.to_dict(), indent=2, ensure_ascii=False))
        else:
            _print_answer(answer, args.context)
        return 0

    print(f"Orchard Ledger support bot ({bot.llm.name}). Empty line to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        _print_answer(bot.answer(question), show_context=False)
    return 0
