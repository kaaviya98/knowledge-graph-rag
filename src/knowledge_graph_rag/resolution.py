"""Entity resolution logic (pure Python, no I/O).

1. `consolidate_document_entities`: merge mentions within one PDF
   (exact keys + aliases, using union-find).
2. `decide_resolution`: decide how a consolidated entity relates to entities
   already in the graph (create, merge, or ask the LLM judge).
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Literal

from knowledge_graph_rag.normalization import (
    alias_key,
    normalize_name,
    normalize_relationship_type,
)
from knowledge_graph_rag.schemas import ChunkExtraction

# Exact name matches for these types are still checked by the LLM judge,
# because different people often share a name.
AMBIGUOUS_NAME_TYPES = {"PERSON"}
MIN_ALIAS_KEY_LENGTH = 2  # ignore one-letter aliases such as "A"


@dataclass
class CandidateEntity:
    """One entity after within-document consolidation, before graph resolution."""

    local_id: str
    name: str
    type: str
    description: str
    names: set[str] = field(default_factory=set)
    keys: set[str] = field(default_factory=set)
    chunk_ids: set[str] = field(default_factory=set)

    @property
    def primary_key(self) -> str:
        return alias_key(self.name, self.type)

    @property
    def text_for_embedding(self) -> str:
        return f"{self.name} ({self.type}): {self.description}"


@dataclass
class CandidateRelationship:
    source_local_id: str
    target_local_id: str
    type: str
    description: str
    chunk_ids: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class ExistingEntity:
    id: str
    name: str
    type: str
    description: str

    @property
    def primary_key(self) -> str:
        return alias_key(self.name, self.type)


@dataclass(frozen=True)
class ResolutionDecision:
    action: Literal["create", "merge", "judge"]
    entity_id: str | None = None


class _UnionFind:
    """Groups items that are connected, e.g. 'IBM' <-> 'International Business Machines'."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self._parent.setdefault(item, item)
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:  # path compression
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, first: str, second: str) -> None:
        first_root, second_root = self.find(first), self.find(second)
        if first_root != second_root:
            self._parent[second_root] = first_root


def consolidate_document_entities(
    extractions: dict[str, ChunkExtraction],
) -> tuple[list[CandidateEntity], list[CandidateRelationship]]:
    """Merge all mentions in one document into candidate entities and relationships."""
    union_find = _UnionFind()
    mentions = []  # (chunk_id, entity, primary_key)

    for chunk_id, extraction in extractions.items():
        for entity in extraction.entities:
            primary_key = alias_key(entity.name, entity.type)
            if not primary_key:
                continue
            union_find.find(primary_key)
            for alias in entity.aliases:
                if len(normalize_name(alias, entity.type)) >= MIN_ALIAS_KEY_LENGTH:
                    union_find.union(primary_key, alias_key(alias, entity.type))
            mentions.append((chunk_id, entity, primary_key))

    grouped = defaultdict(list)
    for chunk_id, entity, primary_key in mentions:
        grouped[union_find.find(primary_key)].append((chunk_id, entity))

    candidates = {
        local_id: _build_candidate(local_id, group) for local_id, group in grouped.items()
    }
    relationships = _consolidate_relationships(extractions, candidates, union_find)
    return list(candidates.values()), relationships


def _build_candidate(local_id: str, group: list) -> CandidateEntity:
    name_counts = Counter(entity.name for _, entity in group)
    # Most frequent name wins; ties go to the longest (most complete) name.
    name = max(name_counts, key=lambda candidate: (name_counts[candidate], len(candidate)))
    entity_type = Counter(entity.type for _, entity in group).most_common(1)[0][0]
    description = max((entity.description for _, entity in group), key=len)

    candidate = CandidateEntity(
        local_id=local_id, name=name, type=entity_type, description=description
    )
    for chunk_id, entity in group:
        candidate.chunk_ids.add(chunk_id)
        for surface_name in [entity.name, *entity.aliases]:
            key = alias_key(surface_name, entity_type)
            if key:
                candidate.names.add(surface_name.strip())
                candidate.keys.add(key)
    return candidate


def _consolidate_relationships(
    extractions: dict[str, ChunkExtraction],
    candidates: dict[str, CandidateEntity],
    union_find: _UnionFind,
) -> list[CandidateRelationship]:
    # Fallback lookup across the whole document: plain name -> candidate ids.
    document_lookup = defaultdict(set)
    for candidate in candidates.values():
        for surface_name in candidate.names:
            document_lookup[normalize_name(surface_name)].add(candidate.local_id)

    merged: dict[tuple[str, str, str], CandidateRelationship] = {}
    for chunk_id, extraction in extractions.items():
        chunk_lookup = _chunk_name_lookup(extraction, union_find)
        for relationship in extraction.relationships:
            source = _resolve_endpoint(relationship.source, chunk_lookup, document_lookup)
            target = _resolve_endpoint(relationship.target, chunk_lookup, document_lookup)
            if not source or not target or source == target:
                continue

            relationship_type = normalize_relationship_type(relationship.type)
            key = (source, target, relationship_type)
            if key not in merged:
                merged[key] = CandidateRelationship(
                    source_local_id=source,
                    target_local_id=target,
                    type=relationship_type,
                    description=relationship.description,
                )
            merged[key].chunk_ids.add(chunk_id)

    return list(merged.values())


def _chunk_name_lookup(extraction: ChunkExtraction, union_find: _UnionFind) -> dict[str, str]:
    """Plain name -> candidate id, for the entities extracted from one chunk."""
    lookup = {}
    for entity in extraction.entities:
        primary_key = alias_key(entity.name, entity.type)
        if not primary_key:
            continue
        local_id = union_find.find(primary_key)
        for surface_name in [entity.name, *entity.aliases]:
            lookup[normalize_name(surface_name)] = local_id
    return lookup


def _resolve_endpoint(
    name: str, chunk_lookup: dict[str, str], document_lookup: dict[str, set[str]]
) -> str | None:
    normalized = normalize_name(name)
    if normalized in chunk_lookup:
        return chunk_lookup[normalized]
    matches = document_lookup.get(normalized, set())
    return next(iter(matches)) if len(matches) == 1 else None


def decide_resolution(
    candidate: CandidateEntity, existing_matches: list[ExistingEntity]
) -> ResolutionDecision:
    """Conservative policy: auto-merge only on a unique, exact, unambiguous name match."""
    if not existing_matches:
        return ResolutionDecision(action="create")

    exact_matches = [
        existing for existing in existing_matches if existing.primary_key == candidate.primary_key
    ]
    if len(exact_matches) == 1 and candidate.type not in AMBIGUOUS_NAME_TYPES:
        return ResolutionDecision(action="merge", entity_id=exact_matches[0].id)

    return ResolutionDecision(action="judge")
