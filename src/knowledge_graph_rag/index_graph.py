"""The indexing workflow as a LangGraph graph.

START -> download_pdf -> read_pdf -> check_already_indexed
      --(already indexed)--> END
      --(new)--> chunk_document -> embed_chunks -> extract_knowledge_graph
             -> consolidate_entities -> resolve_entities -> store_graph -> END
"""

import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from knowledge_graph_rag.chunking import Chunk, chunk_blocks
from knowledge_graph_rag.graph_store import EntityRecord, GraphStore, RelationshipRecord
from knowledge_graph_rag.llm import LanguageModel
from knowledge_graph_rag.normalization import alias_key
from knowledge_graph_rag.pdf import PdfDocument, download_pdf, read_pdf
from knowledge_graph_rag.resolution import (
    CandidateEntity,
    CandidateRelationship,
    ExistingEntity,
    consolidate_document_entities,
    decide_resolution,
)
from knowledge_graph_rag.schemas import ChunkExtraction

LLM_WORKERS = 8  # parallel OpenAI calls
ENTITY_CANDIDATE_LIMIT = 5  # vector candidates per entity
ENTITY_CANDIDATE_MIN_SCORE = 0.75  # recall-oriented: candidates are verified, never auto-merged


class IndexState(TypedDict, total=False):
    url: str
    pdf_bytes: bytes
    document: PdfDocument
    already_indexed: bool
    chunks: list[Chunk]
    chunk_embeddings: list[list[float]]
    extractions: dict[str, ChunkExtraction]
    candidate_entities: list[CandidateEntity]
    candidate_relationships: list[CandidateRelationship]
    entity_records: list[EntityRecord]
    relationship_records: list[RelationshipRecord]


def build_index_graph(llm: LanguageModel, store: GraphStore):
    def download_pdf_node(state: IndexState) -> IndexState:
        print(f"Downloading {state['url']}")
        return {"pdf_bytes": download_pdf(state["url"])}

    def read_pdf_node(state: IndexState) -> IndexState:
        document = read_pdf(state["pdf_bytes"], state["url"])
        print(f"Read '{document.title}': {document.page_count} pages, {len(document.blocks)} blocks")
        return {"document": document}

    def check_already_indexed(state: IndexState) -> IndexState:
        return {"already_indexed": store.is_document_indexed(state["document"].id)}

    def route_after_check(state: IndexState) -> str:
        return "skip" if state["already_indexed"] else "index"

    def chunk_document(state: IndexState) -> IndexState:
        document = state["document"]
        chunks = chunk_blocks(document.blocks, document_id=document.id)
        print(f"Created {len(chunks)} chunks")
        return {"chunks": chunks}

    def embed_chunks(state: IndexState) -> IndexState:
        texts = [chunk.text_for_embedding for chunk in state["chunks"]]
        return {"chunk_embeddings": llm.embed(texts)}

    def extract_knowledge_graph(state: IndexState) -> IndexState:
        chunks = state["chunks"]
        print(f"Extracting entities and relationships from {len(chunks)} chunks...")
        with ThreadPoolExecutor(max_workers=LLM_WORKERS) as pool:
            extractions = pool.map(
                lambda chunk: llm.extract_knowledge_graph(chunk.text_for_embedding), chunks
            )
            return {"extractions": dict(zip((chunk.id for chunk in chunks), extractions))}

    def consolidate_entities(state: IndexState) -> IndexState:
        entities, relationships = consolidate_document_entities(state["extractions"])
        mention_count = sum(len(e.entities) for e in state["extractions"].values())
        print(f"Consolidated {mention_count} entity mentions into {len(entities)} entities")
        return {"candidate_entities": entities, "candidate_relationships": relationships}

    def resolve_entities(state: IndexState) -> IndexState:
        candidates = state["candidate_entities"]
        embeddings = llm.embed([candidate.text_for_embedding for candidate in candidates])

        def resolve(candidate: CandidateEntity, embedding: list[float]) -> tuple[str, str]:
            existing = _find_existing_candidates(store, candidate, embedding)
            decision = decide_resolution(candidate, existing)
            if decision.action == "merge":
                return decision.entity_id, "merged"
            if decision.action == "judge":
                matched_id = llm.find_matching_entity(candidate, existing)
                if matched_id:
                    return matched_id, "merged (LLM judge)"
            return str(uuid.uuid4()), "created"

        with ThreadPoolExecutor(max_workers=LLM_WORKERS) as pool:
            outcomes = list(pool.map(resolve, candidates, embeddings))

        canonical_ids = {
            candidate.local_id: entity_id
            for candidate, (entity_id, _) in zip(candidates, outcomes)
        }
        _print_resolution_summary([outcome for _, outcome in outcomes])

        entity_records = [
            EntityRecord(
                id=canonical_ids[candidate.local_id],
                name=candidate.name,
                type=candidate.type,
                description=candidate.description,
                embedding=embedding,
                aliases=_alias_rows(candidate),
                chunk_ids=sorted(candidate.chunk_ids),
            )
            for candidate, embedding in zip(candidates, embeddings)
        ]
        relationship_records = [
            RelationshipRecord(
                source_id=canonical_ids[relationship.source_local_id],
                target_id=canonical_ids[relationship.target_local_id],
                type=relationship.type,
                description=relationship.description,
                chunk_ids=sorted(relationship.chunk_ids),
            )
            for relationship in state["candidate_relationships"]
        ]
        return {"entity_records": entity_records, "relationship_records": relationship_records}

    def store_graph(state: IndexState) -> IndexState:
        document = state["document"]
        store.save_document_and_chunks(document, state["chunks"], state["chunk_embeddings"])
        store.save_entities(state["entity_records"])
        store.save_relationships(state["relationship_records"])
        store.mark_document_indexed(document.id)
        print(
            f"Stored {len(state['chunks'])} chunks, {len(state['entity_records'])} entities, "
            f"{len(state['relationship_records'])} relationships"
        )
        return {}

    graph = StateGraph(IndexState)
    graph.add_node("download_pdf", download_pdf_node)
    graph.add_node("read_pdf", read_pdf_node)
    graph.add_node("check_already_indexed", check_already_indexed)
    graph.add_node("chunk_document", chunk_document)
    graph.add_node("embed_chunks", embed_chunks)
    graph.add_node("extract_knowledge_graph", extract_knowledge_graph)
    graph.add_node("consolidate_entities", consolidate_entities)
    graph.add_node("resolve_entities", resolve_entities)
    graph.add_node("store_graph", store_graph)

    graph.add_edge(START, "download_pdf")
    graph.add_edge("download_pdf", "read_pdf")
    graph.add_edge("read_pdf", "check_already_indexed")
    graph.add_conditional_edges(
        "check_already_indexed",
        route_after_check,
        {"skip": END, "index": "chunk_document"},
    )
    graph.add_edge("chunk_document", "embed_chunks")
    graph.add_edge("embed_chunks", "extract_knowledge_graph")
    graph.add_edge("extract_knowledge_graph", "consolidate_entities")
    graph.add_edge("consolidate_entities", "resolve_entities")
    graph.add_edge("resolve_entities", "store_graph")
    graph.add_edge("store_graph", END)

    return graph.compile()


def _find_existing_candidates(
    store: GraphStore, candidate: CandidateEntity, embedding: list[float]
) -> list[ExistingEntity]:
    """Candidate generation: exact alias keys first, then vector neighbours of the same type."""
    by_alias = store.find_entities_by_alias_keys(sorted(candidate.keys))
    by_vector = store.find_similar_entities(
        embedding,
        candidate.type,
        limit=ENTITY_CANDIDATE_LIMIT,
        min_score=ENTITY_CANDIDATE_MIN_SCORE,
    )
    unique = {entity.id: entity for entity in by_alias + by_vector}
    return list(unique.values())


def _alias_rows(candidate: CandidateEntity) -> list[dict]:
    rows = {}
    for name in candidate.names:
        key = alias_key(name, candidate.type)
        if key:
            rows.setdefault(key, {"key": key, "name": name})
    return list(rows.values())


def _print_resolution_summary(outcomes: list[str]) -> None:
    counts = {outcome: outcomes.count(outcome) for outcome in sorted(set(outcomes))}
    print("Entity resolution: " + ", ".join(f"{n} {outcome}" for outcome, n in counts.items()))
