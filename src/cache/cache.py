"""Persistent cache for query retrieval results and answers."""

from ..models import MinimalSource

import json
import hashlib
import os

from typing import List, Dict, Optional


class QueryCache:
    """Store query results and invalidate them when the corpus changes."""

    def __init__(
        self,
        path: str = "data/processed/query_cache.json"
    ) -> None:
        """Initialize the cache and load it from disk when valid."""

        self.path = path
        self.fingerprint = generate_index_fingerprint()

        self.cache: Dict[str, List[int]] = {}

        self.load()

    def load(self) -> None:
        """Load cache data when it matches the current corpus fingerprint."""

        if not os.path.exists(self.path):
            return

        try:
            with open(self.path) as f:
                data = json.load(f)

            if data.get("fingerprint") != self.fingerprint:
                self.save()
                return

            self.cache = data.get("queries", {})

        except (OSError, json.JSONDecodeError):
            self.cache = {}

    def save(self) -> None:
        """Persist the cache atomically to disk."""

        os.makedirs(
            os.path.dirname(self.path),
            exist_ok=True
        )

        data = {
            "fingerprint": self.fingerprint,
            "queries": self.cache
        }

        temporary_path = self.path + ".tmp"

        with open(temporary_path, "w") as f:
            json.dump(data, f, indent=2)

        os.replace(temporary_path, self.path)

    def generate_key(self, query: str, k: int) -> str:
        """Generate a stable key for normalized query text and result count."""

        payload = {
            "query": " ".join(query.lower().split()),
            "k": k,
        }

        serialized = json.dumps(payload, sort_keys=True)

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def get(self, query: str, k: int) -> Optional[List[int]]:
        """Return cached chunk identifiers for a query and result count."""

        key = self.generate_key(query, k)

        return self.cache.get(key)

    def set(self, query: str, k: int, chunk_ids: List[int]) -> None:
        """Store chunk identifiers for a query and result count."""

        key = self.generate_key(query, k)

        self.cache[key] = chunk_ids

    def clear(self) -> None:
        """Clear cached queries and persist the empty cache."""

        self.cache = {}
        self.save()


def file_hash(path: str) -> str:
    """Return the SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha256.update(block)

    return sha256.hexdigest()


def generate_index_fingerprint() -> str:
    """Return a fingerprint representing the current search-index data."""

    files = [
        "data/processed/chunks.json",
        "data/processed/index.json",
        "data/processed/document_length.json",
        "data/processed/embeddings.npy"
    ]

    hashes: Dict[str, str] = {
        path: file_hash(path)
        for path in files
    }

    serialized = json.dumps(hashes, sort_keys=True)

    return hashlib.sha256(
        serialized.encode()
    ).hexdigest()


class AnswerCache:
    """Store generated answers and invalidate them when the corpus changes."""

    def __init__(
        self,
        path: str = "data/processed/answer_cache.json"
    ) -> None:
        """Initialize the cache and load it from disk when valid."""

        self.path = path
        self.fingerprint = generate_index_fingerprint()

        self.cache: Dict[str, str] = {}

        self.load()

    def load(self) -> None:
        """Load cached answers when they match current corpus fingerprint."""

        if not os.path.exists(self.path):
            return

        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)

            if data.get("fingerprint") != self.fingerprint:
                self.save()
                return

            self.cache = data.get("answers", {})

        except (OSError, json.JSONDecodeError):
            self.cache = {}

    def save(self) -> None:
        """Persist the answer cache atomically to disk."""

        os.makedirs(
            os.path.dirname(self.path),
            exist_ok=True
        )

        data = {
            "fingerprint": self.fingerprint,
            "answers": self.cache
        }

        temporary_path = self.path + ".tmp"

        with open(temporary_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        os.replace(temporary_path, self.path)

    def generate_key(self, query: str, sources: List[MinimalSource]) -> str:
        """Generate a stable key for the query and generation configuration."""

        payload = {
            "query": " ".join(query.lower().split()),
            "sources": [s.model_dump_json() for s in sources]
        }

        serialized = json.dumps(payload, sort_keys=True)

        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def get(self, query: str, sources: List[MinimalSource]) -> Optional[str]:

        key = self.generate_key(query, sources)

        return self.cache.get(key)

    def set(
        self, query: str, sources: List[MinimalSource], answer: str
    ) -> None:
        """Store a generated answer."""

        key = self.generate_key(query, sources)

        self.cache[key] = answer

    def clear(self) -> None:
        """Clear cached answers and persist the empty cache."""

        self.cache = {}
        self.save()
