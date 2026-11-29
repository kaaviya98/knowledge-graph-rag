"""Neo4j access: schema setup, idempotent writes and retrieval queries (Cypher)."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from neo4j import GraphDatabase

from knowledge_graph_rag.chunking import Chunk
from knowledge_graph_rag.config import Settings
from knowledge_graph_rag.pdf import PdfDocument
from knowledge_graph_rag.resolution import ExistingEntity


@dataclass(frozen=True)
class EntityRecord:
    """A resolved entity ready to be written: canonical id + everything learned about it."""

    id: str
    name: str
    type: str
    description: str
    embedding: list[float]
    aliases: list[dict]  # [{"key": "ORGANIZATION:openai", "name": "OpenAI"}, ...]
    chunk_ids: list[str]


@dataclass(frozen=True)
class RelationshipRecord:
    source_id: str
    target_id: str
    type: str
    description: str
    chunk_ids: list[str]


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    text: str
    section: str
    page_start: int
    page_end: int
    document_title: str
    document_url: str
    score: float | None  # vector similarity; None for chunks found through the graph


@dataclass(frozen=True)
class GraphFact:
    source: str
    relationship: str
    target: str
    description: str
    source_count: int  # number of chunks that support this fact


def schema_statements(embedding_dimensions: int) -> list[str]:
    # Schema commands cannot take query parameters, so the (integer) dimension
    # count is formatted into the statement.
    vector_options = (
        "OPTIONS {indexConfig: {`vector.dimensions`: %d, "
        "`vector.similarity_function`: 'cosine'}}" % embedding_dimensions
    )
    return [
        "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
        "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
        "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE",
        "CREATE CONSTRAINT alias_key IF NOT EXISTS FOR (a:Alias) REQUIRE a.key IS UNIQUE",
        "CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS "
        "FOR (c:Chunk) ON c.embedding " + vector_options,
        "CREATE VECTOR INDEX entity_embedding IF NOT EXISTS "
        "FOR (e:Entity) ON e.embedding " + vector_options,
    ]


class GraphStore:
    def __init__(self, settings: Settings) -> None:
        self._driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_username, settings.neo4j_password),
            notifications_min_severity="OFF",  # keep the CLI output readable
        )
        self._database = settings.neo4j_database
        self._embedding_dimensions = settings.embedding_dimensions

    def close(self) -> None:
        self._driver.close()

    def _run(self, query: str, **parameters) -> list[dict]:
        records, _, _ = self._driver.execute_query(
            query, parameters, database_=self._database
        )
        return [record.data() for record in records]

    # ---------- schema ----------

    def ensure_schema(self) -> None:
        self._driver.verify_connectivity()
        for statement in schema_statements(self._embedding_dimensions):
            self._run(statement)
        self._run("CALL db.awaitIndexes(300)")  # new indexes must be ONLINE before queries

    # ---------- indexing writes ----------

    def is_document_indexed(self, document_id: str) -> bool:
        rows = self._run(
            "MATCH (d:Document {id: $id}) WHERE d.indexed_at IS NOT NULL RETURN d.id",
            id=document_id,
        )
        return bool(rows)

    def save_document_and_chunks(
        self, document: PdfDocument, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None:
        self._run(
            """
            MERGE (d:Document {id: $id})
            SET d.url = $url, d.title = $title, d.page_count = $page_count
            """,
            id=document.id,
            url=document.url,
            title=document.title,
            page_count=document.page_count,
        )
        rows = [
            {
                "id": chunk.id,
                "chunk_index": chunk.chunk_index,
                "section": chunk.section,
                "text": chunk.text,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "embedding": embedding,
            }
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]
        self._run(
            """
            MATCH (d:Document {id: $document_id})
            UNWIND $rows AS row
            MERGE (c:Chunk {id: row.id})
            SET c.document_id = $document_id,
                c.chunk_index = row.chunk_index,
                c.section = row.section,
                c.text = row.text,
                c.page_start = row.page_start,
                c.page_end = row.page_end,
                c.embedding = row.embedding
            MERGE (d)-[:HAS_CHUNK]->(c)
            """,
            document_id=document.id,
            rows=rows,
        )

    def save_entities(self, entities: list[EntityRecord]) -> None:
        rows = [asdict(entity) for entity in entities]
        # 1. Canonical entity nodes. Existing ids keep their name/type (stable identity).
        self._run(
            """
            UNWIND $rows AS row
            MERGE (e:Entity {id: row.id})
            ON CREATE SET e.name = row.name,
                          e.type = row.type,
                          e.description = row.description,
                          e.embedding = row.embedding,
                          e.created_at = datetime()
            """,
            rows=rows,
        )
        # 2. Alias lookup nodes: every known name becomes an indexed key.
        self._run(
            """
            UNWIND $rows AS row
            MATCH (e:Entity {id: row.id})
            UNWIND row.aliases AS alias
            MERGE (a:Alias {key: alias.key})
            ON CREATE SET a.name = alias.name
            MERGE (a)-[:REFERS_TO]->(e)
            """,
            rows=rows,
        )
        # 3. Provenance: which chunks mention the entity.
        self._run(
            """
            UNWIND $rows AS row
            MATCH (e:Entity {id: row.id})
            UNWIND row.chunk_ids AS chunk_id
            MATCH (c:Chunk {id: chunk_id})
            MERGE (c)-[:MENTIONS]->(e)
            """,
            rows=rows,
        )

    def save_relationships(self, relationships: list[RelationshipRecord]) -> None:
        self._run(
            """
            UNWIND $rows AS row
            MATCH (source:Entity {id: row.source_id})
            MATCH (target:Entity {id: row.target_id})
            MERGE (source)-[r:RELATED_TO {type: row.type}]->(target)
            ON CREATE SET r.description = row.description, r.chunk_ids = []
            SET r.chunk_ids = r.chunk_ids
                + [chunk_id IN row.chunk_ids WHERE NOT chunk_id IN r.chunk_ids]
            """,
            rows=[asdict(relationship) for relationship in relationships],
        )

    def mark_document_indexed(self, document_id: str) -> None:
        """Written last, so a crashed run is retried instead of being skipped."""
        self._run(
            "MATCH (d:Document {id: $id}) SET d.indexed_at = $indexed_at",
            id=document_id,
            indexed_at=datetime.now(timezone.utc).isoformat(),
        )

    # ---------- entity resolution lookups ----------

    def find_entities_by_alias_keys(self, keys: list[str]) -> list[ExistingEntity]:
        rows = self._run(
            """
            MATCH (a:Alias)-[:REFERS_TO]->(e:Entity)
            WHERE a.key IN $keys
            RETURN DISTINCT e.id AS id, e.name AS name, e.type AS type,
                            e.description AS description
            """,
            keys=keys,
        )
        return [ExistingEntity(**row) for row in rows]

    def find_similar_entities(
        self, embedding: list[float], entity_type: str, limit: int, min_score: float
    ) -> list[ExistingEntity]:
        """Vector candidates only: similar is not the same, the caller decides."""
        rows = self._run(
            """
            MATCH (e:Entity)
              SEARCH e IN (VECTOR INDEX entity_embedding FOR $embedding LIMIT $search_size)
              SCORE AS score
            WITH e, score
            WHERE e.type = $type AND score >= $min_score
            RETURN e.id AS id, e.name AS name, e.type AS type, e.description AS description
            ORDER BY score DESC
            LIMIT $limit
            """,
            search_size=limit * 4,  # over-fetch because the type filter runs after the search
            embedding=embedding,
            type=entity_type,
            min_score=min_score,
            limit=limit,
        )
        return [ExistingEntity(**row) for row in rows]

    # ---------- retrieval ----------

    def search_chunks(self, embedding: list[float], limit: int) -> list[RetrievedChunk]:
        rows = self._run(
            """
            MATCH (c:Chunk)
              SEARCH c IN (VECTOR INDEX chunk_embedding FOR $embedding LIMIT $limit)
              SCORE AS score
            MATCH (d:Document)-[:HAS_CHUNK]->(c)
            RETURN c.id AS id, c.text AS text, c.section AS section,
                   c.page_start AS page_start, c.page_end AS page_end,
                   d.title AS document_title, d.url AS document_url, score
            ORDER BY score DESC
            """,
            limit=limit,
            embedding=embedding,
        )
        return [RetrievedChunk(**row) for row in rows]

    def find_seed_entities(
        self, chunk_ids: list[str], question_embedding: list[float], limit: int, min_score: float
    ) -> list[str]:
        """Entities to start graph traversal from: mentioned in the top chunks,
        or semantically close to the question itself."""
        mentioned = self._run(
            """
            MATCH (c:Chunk)-[:MENTIONS]->(e:Entity)
            WHERE c.id IN $chunk_ids
            RETURN e.id AS id, count(c) AS mentions
            ORDER BY mentions DESC
            LIMIT $limit
            """,
            chunk_ids=chunk_ids,
            limit=limit,
        )
        similar = self._run(
            """
            MATCH (e:Entity)
              SEARCH e IN (VECTOR INDEX entity_embedding FOR $embedding LIMIT $limit)
              SCORE AS score
            WITH e, score
            WHERE score >= $min_score
            RETURN e.id AS id
            """,
            limit=limit,
            embedding=question_embedding,
            min_score=min_score,
        )
        return list(dict.fromkeys(row["id"] for row in mentioned + similar))

    def find_facts_around(self, entity_ids: list[str], limit: int) -> list[GraphFact]:
        rows = self._run(
            """
            MATCH (seed:Entity)-[r:RELATED_TO]-(:Entity)
            WHERE seed.id IN $entity_ids
            WITH DISTINCT r
            RETURN startNode(r).name AS source, r.type AS relationship,
                   endNode(r).name AS target, r.description AS description,
                   size(r.chunk_ids) AS source_count
            ORDER BY source_count DESC
            LIMIT $limit
            """,
            entity_ids=entity_ids,
            limit=limit,
        )
        return [GraphFact(**row) for row in rows]

    def find_chunks_through_graph(
        self, entity_ids: list[str], exclude_chunk_ids: list[str], limit: int
    ) -> list[RetrievedChunk]:
        """Chunks (possibly from other PDFs) that mention the seed entities or their
        direct neighbours. This is the cross-document hop plain RAG cannot make."""
        rows = self._run(
            """
            MATCH (seed:Entity) WHERE seed.id IN $entity_ids
            OPTIONAL MATCH (seed)-[:RELATED_TO]-(neighbor:Entity)
            WITH collect(DISTINCT seed) + collect(DISTINCT neighbor) AS entities
            UNWIND entities AS entity
            MATCH (c:Chunk)-[:MENTIONS]->(entity)
            WHERE NOT c.id IN $exclude_chunk_ids
            WITH c, count(DISTINCT entity) AS shared_entities
            ORDER BY shared_entities DESC
            LIMIT $limit
            MATCH (d:Document)-[:HAS_CHUNK]->(c)
            RETURN c.id AS id, c.text AS text, c.section AS section,
                   c.page_start AS page_start, c.page_end AS page_end,
                   d.title AS document_title, d.url AS document_url, null AS score
            """,
            entity_ids=entity_ids,
            exclude_chunk_ids=exclude_chunk_ids,
            limit=limit,
        )
        return [RetrievedChunk(**row) for row in rows]
