# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project

**Knowledge Graph RAG**: a small, **CLI-only** project built for interview
learning. The goal is to understand Graph RAG end to end: PDF → chunks →
entities and relationships → Neo4j graph and embeddings → retrieval → grounded
answers.

Multiple PDFs are indexed over time into **one shared knowledge graph**. The
same real-world entity found in different PDFs must resolve to the same
canonical graph entity, so questions can be answered across documents.

Prioritize a working end-to-end implementation and understanding over production
infrastructure.

## Tech Stack

| Concern | Choice |
|---|---|
| Language | Python 3.12 |
| Dependency management | `uv` (package layout: `src/knowledge_graph_rag/`) |
| CLI | Python standard library `argparse` (no CLI framework) |
| PDF download | `httpx` |
| PDF text extraction | PyMuPDF |
| Chunking | Custom section-aware chunking (no library splitter) |
| Entity/relationship extraction | OpenAI structured output |
| Embeddings | OpenAI |
| Answer generation | OpenAI |
| Graph storage and vector retrieval | Neo4j (vector indexes on chunks and entities) |
| Workflow orchestration | LangGraph (indexing and querying workflows) |
| Configuration | `python-dotenv` |

Use the official OpenAI and Neo4j Python clients directly. Do not add LangChain
wrappers unless they are clearly needed.

## Operations

```
uv run python -m knowledge_graph_rag index "<pdf_url>"
uv run python -m knowledge_graph_rag chat
```

1. **`index <pdf_url>`**: download the PDF, extract its text, chunk it, extract
   entities and relationships, resolve entities against the shared graph, then
   save chunks, embeddings, entities and relationships in Neo4j.
2. **`chat`**: an interactive loop that retrieves relevant chunks (vector
   search) plus graph context (related entities and relationships, including
   chunks from other PDFs), then generates answers grounded in the PDFs.

Each operation is a LangGraph workflow made of small, single-purpose nodes.

## Graph Model

```
(:Document {id, url, title, page_count, indexed_at})
  -[:HAS_CHUNK]->(:Chunk {id, document_id, chunk_index, section, page_start, page_end, text, embedding})
  -[:MENTIONS]->(:Entity {id, name, type, description, embedding})
(:Alias {key, name})-[:REFERS_TO]->(:Entity)
(:Entity)-[:RELATED_TO {type, description, chunk_ids}]->(:Entity)
```

- `Document.id`: SHA-256 hash of the PDF bytes, so the same file is never
  indexed twice.
- `Chunk.id`: `"{document_id}:{chunk_index}"`.
- `Entity.id`: an **immutable** UUID. Names and aliases are lookup keys, never
  the identity.
- `Alias.key`: `"{TYPE}:{normalized name}"`, unique and indexed, so lookups are
  scalable and namespaced by entity type.
- Provenance: chunk → document and page; entity ← `MENTIONS` from chunks;
  relationship → `chunk_ids`.

## Entity Resolution Policy

Resolution is conservative: a missed merge is acceptable, but a wrong merge is
not.

1. **Extraction:** the LLM returns complete canonical names, a fixed entity type,
   aliases and a one-line description.
2. **Exact key:** names are normalized into type-namespaced keys.
3. **Within a document:** mentions sharing a key, or linked through an alias, are
   merged with union-find.
4. **Against the existing graph:** candidates come from an exact `Alias` lookup
   and from the entity vector index (filtered by type).
   - Vector similarity only **generates candidates**. It never merges on its own.
   - An automatic merge happens only on an exact, unambiguous match: one
     candidate entity, matched on the primary name key.
   - Any other candidate set goes to an **LLM judge** that compares names, types
     and descriptions, and may answer "none".
5. **Write:** idempotent `MERGE` on canonical ids. The surviving canonical id is
   preserved; aliases accumulate as `Alias` nodes.

## Out of Scope

- **No** FastAPI, Django or any web application.
- **No** PostgreSQL.
- **No** separate vector database. Neo4j handles vector retrieval.
- **No** Docker requirement. Neo4j may run locally or in Neo4j Aura.
- **No** unnecessary frameworks or abstractions.

## How to Work With Me

### Scope

- Implement only the task I explicitly request, and do not add features beyond
  it.
- If a task seems to need work outside its scope, stop and ask first.

### Teaching

- Explain what each component does, why it exists and how it fits into the
  pipeline.
- Explain unfamiliar libraries and abstractions (e.g. LangGraph `StateGraph`,
  Neo4j vector indexes, Cypher, OpenAI structured output).
- After implementing, give a clear walkthrough of the code. I must be able to
  explain every part of it in an interview.
- Ask checkpoint questions only when I ask for them, not after every step.

### Simplicity

- Prefer the simplest implementation that works end to end and still scales
  with more PDFs.
- Keep the code small and readable. Avoid premature abstraction.

### Safety

- **Do not install or add dependencies without asking.** Propose each package
  and explain why it is needed, then wait for approval.
- **Do not run destructive commands without asking** (e.g. deleting files,
  clearing Neo4j data, `git reset --hard`, force pushes).
- Read secrets (OpenAI API key, Neo4j credentials) from environment variables or
  a git-ignored `.env` file. Never hard-code or commit them.

## Code Standards

- Clean code with meaningful, descriptive names.
- Small, focused modules with a single responsibility.
- Keep the core logic (chunking, normalization, entity resolution, prompts)
  separate from I/O (OpenAI calls, Neo4j queries, HTTP downloads).
- Automated tests are not required for now unless I ask for them.
