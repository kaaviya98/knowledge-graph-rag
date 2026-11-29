# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project

**Knowledge Graph RAG**: a very small, **CLI-only** project built for interview
learning. The goal is to understand Graph RAG end to end: PDF → chunks →
entities and relationships → Neo4j graph and embeddings → retrieval → grounded
answers.

**Deadline: 9:51 AM on 2026-11-29.** Prioritize a working end-to-end
implementation and understanding over production infrastructure.

## Tech Stack

| Concern | Choice |
|---|---|
| Language | Python 3.12 |
| Dependency management | `uv` (package layout: `src/knowledge_graph_rag/`) |
| CLI | Python standard library `argparse` (no CLI framework) |
| PDF input | Downloaded from a URL |
| PDF text extraction | PyMuPDF |
| Chunking | Simple custom chunking (no library splitter) |
| Entity/relationship extraction | OpenAI |
| Embeddings | OpenAI |
| Answer generation | OpenAI |
| Graph storage and vector retrieval | Neo4j (with a Neo4j vector index) |
| Workflow orchestration | LangGraph (indexing and querying workflows) |

Use the official OpenAI and Neo4j Python clients directly. Do not add LangChain
wrappers unless they are clearly needed.

## Operations

The CLI has two commands:

1. **`index <pdf_url>`**: download the PDF, extract its text, chunk it, extract
   entities and relationships, then save the chunks, embeddings, entities and
   relationships in Neo4j.
2. **`chat`**: an interactive loop that accepts questions, retrieves relevant
   chunks (vector search) and their graph context (related entities and
   relationships), and generates answers grounded in the PDF.

Each operation is a LangGraph workflow made of small, single-purpose steps.

## Out of Scope

- **No** FastAPI, Django or any web application.
- **No** PostgreSQL.
- **No** separate vector database. Neo4j handles vector retrieval.
- **No** Docker requirement. Neo4j may run locally or in Neo4j Aura.
- **No** unnecessary frameworks or abstractions.

## How to Work With Me

### Scope

- **Implement only the task I explicitly request.** Do not build the whole
  application at once, and do not add features, files or modules beyond the
  request.
- If a task seems to need work outside its scope, stop and ask first.

### Teaching

- **Before implementing, briefly explain** what each component does, why it
  exists and how it fits into the pipeline.
- **Explain unfamiliar libraries and abstractions** (e.g. LangGraph `StateGraph`,
  Neo4j vector indexes, Cypher queries, OpenAI structured output) before using
  them.
- After implementing, give a short walkthrough of the code. I must be able to
  explain every part of it in an interview.
- Keep explanations concise because of the deadline.

### Simplicity

- Prefer the simplest implementation that works end to end.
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
- Keep the core logic (e.g. chunking, building prompts) separate from I/O
  (OpenAI calls, Neo4j queries, HTTP downloads) so it can be tested in isolation.
- Write focused tests for the core logic. These tests must not need a running
  Neo4j instance or real OpenAI calls.
