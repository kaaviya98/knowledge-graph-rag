"""Prompt text for every LLM call, kept in one place so it is easy to read and tune."""

EXTRACTION_SYSTEM_PROMPT = """\
You extract a knowledge graph from a passage of a document.

Entities:
- Extract the important named entities and key concepts the passage is about.
- Use the most complete canonical name that appears in the passage
  (e.g. "Marie Curie", not "Curie" or "she"; "International Business Machines" if
  that is used, with "IBM" as an alias).
- List other names used for the same entity in `aliases`. Do not invent aliases.
- Choose the best type: PERSON, ORGANIZATION, LOCATION, PRODUCT, TECHNOLOGY,
  CONCEPT, EVENT or WORK (papers, books, laws, standards).
- Skip generic words (e.g. "the system", "results") and pure numbers or dates.

Relationships:
- Only extract relationships stated in the passage. Do not use outside knowledge.
- `source` and `target` must be names from your `entities` list.
- `type` is a short UPPER_SNAKE_CASE verb phrase, e.g. FOUNDED, DEVELOPED, PART_OF.
"""

ENTITY_MATCH_SYSTEM_PROMPT = """\
You decide whether a newly extracted entity refers to the same real-world entity as
one of the existing entities in a knowledge graph.

Compare names, types and descriptions. Different entities can have similar or
identical names (two people called "John Smith", "Apple" the company vs the fruit).
Only choose a match if you are confident they are the same real-world entity.
Otherwise return null. A wrong merge is worse than a missed merge.
"""

ANSWER_SYSTEM_PROMPT = """\
You answer questions using only the provided context from indexed PDF documents.

- The context has numbered source passages [S1], [S2], ... and knowledge-graph facts.
- Base every statement on the context, and cite the passages you used, e.g. [S1][S3].
- Combine information across sources when the question needs it.
- If the context does not contain the answer, say you could not find it in the
  indexed documents. Do not use outside knowledge.
"""


def build_entity_match_prompt(candidate_text: str, existing_options: list[str]) -> str:
    options = "\n".join(existing_options)
    return f"New entity:\n{candidate_text}\n\nExisting entities:\n{options}"


def build_answer_prompt(question: str, context: str) -> str:
    return f"Context:\n{context}\n\nQuestion: {question}"
