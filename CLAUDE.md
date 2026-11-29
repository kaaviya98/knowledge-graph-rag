# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project

**Knowledge Graph RAG**, built from scratch with Python, Neo4j and LangGraph.

This is a **hands-on learning project**. The goal is for the developer to deeply
understand Graph RAG, Neo4j, graph-based retrieval, LangChain and LangGraph.
Building a working system matters, but understanding how and why it works matters
more. Optimize for clarity and learning, not speed or feature count.

## Architecture Goals

- **Neo4j** is the single store for the knowledge graph.
  - Document chunks and their embeddings are stored as nodes in Neo4j.
  - Entities and relationships extracted from documents are stored in Neo4j.
  - Vector retrieval uses **Neo4j vector indexes** (not a separate vector database).
- **LangChain** is used only where its components add real value
  (e.g. document loaders, text splitters, LLM/embedding wrappers).
  Do not wrap simple logic in LangChain abstractions for their own sake.
- **LangGraph** orchestrates workflows (ingestion and question-answering pipelines).
- The pipeline is built **incrementally**, one stage at a time:
  1. PDF ingestion
  2. Chunking and embedding
  3. Entity and relationship extraction
  4. Graph construction
  5. Retrieval (vector, graph and hybrid)
  6. Answer generation

## How to Work With Me

### Scope

- **Implement only the task I explicitly request.** Do not implement the whole
  application, and do not add features, files or modules beyond the request.
- Do not skip learning stages or jump ahead in the pipeline.
- If a task seems to require work outside its scope, stop and ask first.

### Teaching First

- **Before implementing, explain the concepts and the architecture** involved:
  what we are building, why, and how it fits into the overall system.
- **Explain unfamiliar libraries and abstractions** (e.g. what a LangGraph
  `StateGraph` is, how a Neo4j vector index works, what a LangChain `Runnable` is)
  before using them.
- After implementing, briefly walk through the code so I understand it.
- I must understand every line of code in this project. If something is
  non-obvious, explain it.

### Simplicity

- Prefer simple, explicit implementations before advanced abstractions.
- Introduce a framework abstraction only after the plain version is understood,
  or when it clearly simplifies the code.

### Safety

- **Do not install dependencies without asking.** Propose the package and
  explain why it is needed, then wait for approval.
- **Do not run destructive commands without asking** (e.g. deleting files,
  dropping or clearing Neo4j data, `git reset --hard`, force pushes).

## Code Standards

- Clean code with meaningful, descriptive names.
- **Keep business logic separated from infrastructure.** Domain logic (chunking,
  extraction, retrieval strategy) should not depend directly on Neo4j drivers,
  LLM clients or other I/O; pass those in or hide them behind small interfaces.
- Small, focused modules with a single responsibility.
- **Write tests** for new functionality. Business logic should be testable
  without a running Neo4j instance or real LLM calls.
