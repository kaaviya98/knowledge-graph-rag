"""The question-answering workflow as a LangGraph graph.

START -> embed_question -> retrieve_chunks -> expand_through_graph
      --(nothing found)--> no_answer -> END
      --(context found)--> build_context -> generate_answer -> END
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from knowledge_graph_rag.graph_store import GraphFact, GraphStore, RetrievedChunk
from knowledge_graph_rag.llm import LanguageModel

VECTOR_CHUNK_LIMIT = 6  # semantic entry points
SEED_ENTITY_LIMIT = 10  # entities to traverse from
ENTITY_MATCH_MIN_SCORE = 0.5  # question <-> entity similarity for extra seeds
FACT_LIMIT = 25
GRAPH_CHUNK_LIMIT = 4  # extra chunks reached through the graph (often from other PDFs)


class ChatState(TypedDict, total=False):
    question: str
    question_embedding: list[float]
    vector_chunks: list[RetrievedChunk]
    graph_chunks: list[RetrievedChunk]
    facts: list[GraphFact]
    sources: list[RetrievedChunk]
    context: str
    answer: str


def build_chat_graph(llm: LanguageModel, store: GraphStore):
    def embed_question(state: ChatState) -> ChatState:
        return {"question_embedding": llm.embed([state["question"]])[0]}

    def retrieve_chunks(state: ChatState) -> ChatState:
        chunks = store.search_chunks(state["question_embedding"], limit=VECTOR_CHUNK_LIMIT)
        return {"vector_chunks": chunks}

    def expand_through_graph(state: ChatState) -> ChatState:
        vector_chunk_ids = [chunk.id for chunk in state["vector_chunks"]]
        seed_ids = store.find_seed_entities(
            vector_chunk_ids,
            state["question_embedding"],
            limit=SEED_ENTITY_LIMIT,
            min_score=ENTITY_MATCH_MIN_SCORE,
        )
        if not seed_ids:
            return {"facts": [], "graph_chunks": []}
        return {
            "facts": store.find_facts_around(seed_ids, limit=FACT_LIMIT),
            "graph_chunks": store.find_chunks_through_graph(
                seed_ids, exclude_chunk_ids=vector_chunk_ids, limit=GRAPH_CHUNK_LIMIT
            ),
        }

    def route_after_retrieval(state: ChatState) -> str:
        has_context = state["vector_chunks"] or state["graph_chunks"] or state["facts"]
        return "answer" if has_context else "no_answer"

    def build_context(state: ChatState) -> ChatState:
        sources = state["vector_chunks"] + state["graph_chunks"]
        return {"sources": sources, "context": format_context(sources, state["facts"])}

    def generate_answer(state: ChatState) -> ChatState:
        return {"answer": llm.answer(state["question"], state["context"])}

    def no_answer(state: ChatState) -> ChatState:
        return {"answer": "Nothing relevant is indexed yet. Index a PDF first.", "sources": []}

    graph = StateGraph(ChatState)
    graph.add_node("embed_question", embed_question)
    graph.add_node("retrieve_chunks", retrieve_chunks)
    graph.add_node("expand_through_graph", expand_through_graph)
    graph.add_node("build_context", build_context)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("no_answer", no_answer)

    graph.add_edge(START, "embed_question")
    graph.add_edge("embed_question", "retrieve_chunks")
    graph.add_edge("retrieve_chunks", "expand_through_graph")
    graph.add_conditional_edges(
        "expand_through_graph",
        route_after_retrieval,
        {"answer": "build_context", "no_answer": "no_answer"},
    )
    graph.add_edge("build_context", "generate_answer")
    graph.add_edge("generate_answer", END)
    graph.add_edge("no_answer", END)

    return graph.compile()


def format_source_label(chunk: RetrievedChunk) -> str:
    pages = (
        f"p. {chunk.page_start}"
        if chunk.page_start == chunk.page_end
        else f"pp. {chunk.page_start}-{chunk.page_end}"
    )
    section = f" ({chunk.section})" if chunk.section else ""
    return f"{chunk.document_title}, {pages}{section}"


def format_context(sources: list[RetrievedChunk], facts: list[GraphFact]) -> str:
    passages = [
        f"[S{number}] {format_source_label(chunk)}\n{chunk.text}"
        for number, chunk in enumerate(sources, start=1)
    ]
    fact_lines = [
        f"- {fact.source} -[{fact.relationship}]-> {fact.target}: {fact.description} "
        f"(supported by {fact.source_count} passage(s))"
        for fact in facts
    ]
    sections = ["Source passages:\n\n" + "\n\n".join(passages)]
    if fact_lines:
        sections.append("Knowledge graph facts:\n" + "\n".join(fact_lines))
    return "\n\n".join(sections)
