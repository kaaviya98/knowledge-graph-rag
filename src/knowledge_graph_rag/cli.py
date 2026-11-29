"""Command-line interface: parses arguments, wires dependencies and runs a workflow."""

import argparse

from knowledge_graph_rag.chat_graph import build_chat_graph, format_source_label
from knowledge_graph_rag.config import load_settings
from knowledge_graph_rag.graph_store import GraphStore
from knowledge_graph_rag.index_graph import build_index_graph
from knowledge_graph_rag.llm import LanguageModel

EXIT_COMMANDS = {"exit", "quit", ":q"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="knowledge_graph_rag",
        description="Index PDFs into a Neo4j knowledge graph and chat with them.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    index_parser = subcommands.add_parser("index", help="Index a PDF from a URL.")
    index_parser.add_argument("pdf_url", help="URL of the PDF to index.")

    subcommands.add_parser("chat", help="Ask questions about the indexed PDFs.")

    return parser


def run_index(pdf_url: str, llm: LanguageModel, store: GraphStore) -> None:
    final_state = build_index_graph(llm, store).invoke({"url": pdf_url})
    if final_state.get("already_indexed"):
        print(f"'{final_state['document'].title}' is already indexed. Nothing to do.")
    else:
        print("Indexing complete.")


def run_chat(llm: LanguageModel, store: GraphStore) -> None:
    chat_graph = build_chat_graph(llm, store)
    print("Ask a question about your indexed PDFs. Type 'exit' to quit.")

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.lower() in EXIT_COMMANDS:
            return
        if not question:
            continue

        final_state = chat_graph.invoke({"question": question})
        print(f"\nAssistant: {final_state['answer']}")
        _print_sources(final_state.get("sources", []))


def _print_sources(sources: list) -> None:
    if not sources:
        return
    print("\nSources:")
    for number, chunk in enumerate(sources, start=1):
        print(f"  [S{number}] {format_source_label(chunk)}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings()
    llm = LanguageModel(settings)
    store = GraphStore(settings)

    try:
        store.ensure_schema()
        if args.command == "index":
            run_index(args.pdf_url, llm, store)
        elif args.command == "chat":
            run_chat(llm, store)
    finally:
        store.close()

    return 0
