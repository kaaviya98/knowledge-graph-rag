"""Application settings loaded from environment variables (or a local .env file)."""

import os
from dataclasses import dataclass

from dotenv import find_dotenv, load_dotenv


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    chat_model: str
    embedding_model: str
    embedding_dimensions: int
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    neo4j_database: str


def _required(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def load_settings() -> Settings:
    load_dotenv(find_dotenv(usecwd=True))  # .env in the directory you run the CLI from
    return Settings(
        openai_api_key=_required("OPENAI_API_KEY"),
        chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini"),
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        embedding_dimensions=int(os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "1536")),
        neo4j_uri=_required("NEO4J_URI"),
        neo4j_username=_required("NEO4J_USERNAME"),
        neo4j_password=_required("NEO4J_PASSWORD"),
        neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
    )
