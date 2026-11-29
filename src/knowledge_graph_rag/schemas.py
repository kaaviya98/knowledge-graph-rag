"""Pydantic models describing the JSON the LLM must return (OpenAI structured output)."""

from typing import Literal

from pydantic import BaseModel, Field

EntityType = Literal[
    "PERSON",
    "ORGANIZATION",
    "LOCATION",
    "PRODUCT",
    "TECHNOLOGY",
    "CONCEPT",
    "EVENT",
    "WORK",
]


class ExtractedEntity(BaseModel):
    name: str = Field(description="Most complete canonical name, e.g. 'Marie Curie', not 'Curie'.")
    type: EntityType
    aliases: list[str] = Field(description="Other names used for this entity in the text.")
    description: str = Field(description="One short sentence describing the entity.")


class ExtractedRelationship(BaseModel):
    source: str = Field(description="Name of the source entity, exactly as in `entities`.")
    target: str = Field(description="Name of the target entity, exactly as in `entities`.")
    type: str = Field(description="UPPER_SNAKE_CASE verb phrase, e.g. FOUNDED, DEVELOPED.")
    description: str = Field(description="One sentence stating the fact from the text.")


class ChunkExtraction(BaseModel):
    entities: list[ExtractedEntity]
    relationships: list[ExtractedRelationship]


class EntityMatchDecision(BaseModel):
    matching_entity_id: str | None = Field(
        description="Id of the existing entity that is the same real-world entity, or null."
    )
    reason: str
