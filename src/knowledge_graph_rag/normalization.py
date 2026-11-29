"""Name normalization: turn surface names into stable lookup keys."""

import re
import unicodedata

_LEGAL_SUFFIXES = {
    "inc", "incorporated", "ltd", "limited", "llc", "corp",
    "corporation", "co", "plc", "gmbh", "ag", "sa",
}
_NON_WORD = re.compile(r"[^\w\s]")
_WHITESPACE = re.compile(r"\s+")


def normalize_name(name: str, entity_type: str | None = None) -> str:
    """'  The OpenAI, Inc. ' -> 'openai' (for ORGANIZATION)."""
    text = unicodedata.normalize("NFKC", name).casefold()
    text = text.replace("&", " and ")
    text = _NON_WORD.sub(" ", text)
    words = _WHITESPACE.sub(" ", text).strip().split(" ")

    if len(words) > 1 and words[0] == "the":
        words = words[1:]
    if entity_type == "ORGANIZATION":
        while len(words) > 1 and words[-1] in _LEGAL_SUFFIXES:
            words = words[:-1]

    return " ".join(word for word in words if word)


def alias_key(name: str, entity_type: str) -> str:
    """Type-namespaced lookup key, e.g. 'ORGANIZATION:openai'. Empty if the name is empty."""
    normalized = normalize_name(name, entity_type)
    return f"{entity_type}:{normalized}" if normalized else ""


def normalize_relationship_type(relationship_type: str) -> str:
    """'founded by' -> 'FOUNDED_BY'."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", relationship_type).strip("_").upper()
    return cleaned or "RELATED_TO"
