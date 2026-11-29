"""OpenAI calls: embeddings, knowledge-graph extraction, entity matching and answers."""

from openai import OpenAI

from knowledge_graph_rag import prompts
from knowledge_graph_rag.config import Settings
from knowledge_graph_rag.resolution import CandidateEntity, ExistingEntity
from knowledge_graph_rag.schemas import ChunkExtraction, EntityMatchDecision

EMBEDDING_BATCH_SIZE = 256


class LanguageModel:
    def __init__(self, settings: Settings) -> None:
        self._client = OpenAI(api_key=settings.openai_api_key, max_retries=5)
        self._chat_model = settings.chat_model
        self._embedding_model = settings.embedding_model
        self._embedding_dimensions = settings.embedding_dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed many texts with as few API calls as possible (batches)."""
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            response = self._client.embeddings.create(
                model=self._embedding_model,
                input=texts[start : start + EMBEDDING_BATCH_SIZE],
                dimensions=self._embedding_dimensions,
            )
            embeddings.extend(item.embedding for item in response.data)
        return embeddings

    def extract_knowledge_graph(self, passage: str) -> ChunkExtraction:
        completion = self._client.chat.completions.parse(
            model=self._chat_model,
            temperature=0,
            messages=[
                {"role": "system", "content": prompts.EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": passage},
            ],
            response_format=ChunkExtraction,
        )
        return completion.choices[0].message.parsed or ChunkExtraction(
            entities=[], relationships=[]
        )

    def find_matching_entity(
        self, candidate: CandidateEntity, existing_entities: list[ExistingEntity]
    ) -> str | None:
        """Ask the LLM which existing entity (if any) is the same as the candidate."""
        options = [
            f"- id={entity.id} | {entity.name} ({entity.type}): {entity.description}"
            for entity in existing_entities
        ]
        completion = self._client.chat.completions.parse(
            model=self._chat_model,
            temperature=0,
            messages=[
                {"role": "system", "content": prompts.ENTITY_MATCH_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": prompts.build_entity_match_prompt(
                        candidate.text_for_embedding, options
                    ),
                },
            ],
            response_format=EntityMatchDecision,
        )
        decision = completion.choices[0].message.parsed
        valid_ids = {entity.id for entity in existing_entities}
        if decision and decision.matching_entity_id in valid_ids:
            return decision.matching_entity_id
        return None  # no match, or the model returned an id we did not offer

    def answer(self, question: str, context: str) -> str:
        completion = self._client.chat.completions.create(
            model=self._chat_model,
            temperature=0,
            messages=[
                {"role": "system", "content": prompts.ANSWER_SYSTEM_PROMPT},
                {"role": "user", "content": prompts.build_answer_prompt(question, context)},
            ],
        )
        return completion.choices[0].message.content or ""
