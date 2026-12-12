"""Semantic retrieval based on dense vector embeddings."""

import numpy as np
import json
from typing import List, Dict, Any, Optional


class SemanticSearch:
    """Generate and search chunk embeddings using a sentence encoder."""

    def __init__(self, chunks: Optional[List[Any]] = None) -> None:
        """Initialize the encoder and optional chunk embeddings."""
        self.chunk_ids: List[int] = []
        self.contents: List[str] = []
        if chunks:
            self.chunk_ids = [c.id for c in chunks]
            self.contents = [
                f"Document: {c.document.removeprefix('data/raw/vllm-0.10.1/')}"
                + "\n\n"
                + f"Context: {c.context}"
                + "\n\n"
                + f"Content: {c.content}"
                for c in chunks
            ]
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(
            "sentence-transformers/static-retrieval-mrl-en-v1",
            device="cpu"
        )
        self.embeddings: Any = None

    def generate_embeddings(self) -> None:
        """Encode chunk contents and store their embeddings."""

        self.embeddings = self.model.encode(
            self.contents,
            batch_size=256,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

    def save(self, path: str = "data/processed/embeddings.npy") -> None:
        """Save generated embeddings to a NumPy file."""
        np.save(path, self.embeddings)

    def load(self, path: str = "data/processed/embeddings.npy") -> None:
        """Load chunk identifiers and embeddings from disk."""
        with open("data/processed/chunks.json") as f:
            chunk_dict = json.load(f)
            self.chunk_ids = [int(k) for k in chunk_dict.keys()]
        self.embeddings = np.load(path)

    def encode_queries(self, queries: List[str]) -> Any:
        """Normalize and encode a list of questions."""
        # queries = [q.lower().replace("_", " ") for q in queries]

        return self.model.encode(
            queries,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

    def search(self, query: str) -> List[Dict[str, Any]]:
        """Rank chunks semantically for a text query."""
        if self.embeddings is None:
            raise ValueError("Embeddings have not been generated.")

        query_embedding = self.encode_queries([query])[0]

        # calculate cosines with dot product
        scores = np.dot(self.embeddings, query_embedding)

        # sort scores and reverse the list
        indices = np.argsort(scores)[::-1]

        return [
            {
                "chunk": self.chunk_ids[i],
                "score": float(scores[i])
            }
            for i in indices
        ]

    def search_embeddings(self, query_embedding: Any) -> List[Dict[str, Any]]:
        """Rank chunks semantically for a precomputed query embedding."""
        if self.embeddings is None:
            raise ValueError("Embeddings have not been generated.")

        scores = np.dot(self.embeddings, query_embedding)

        indices = np.argsort(scores, kind="stable")[::-1]

        return [
            {
                "chunk": self.chunk_ids[i],
                "score": float(scores[i])
            }
            for i in indices
        ]

    def update_embeddings(
        self,
        removed_chunk_ids: List[int],
        new_chunks: List[Any]
    ) -> None:
        """Replace embeddings only for changed chunks and keep the rest."""

        if self.embeddings is None:
            raise ValueError("Embeddings have not been loaded.")

        removed = {int(chunk_id) for chunk_id in removed_chunk_ids}
        if len(self.chunk_ids) != len(self.embeddings):
            raise ValueError(
                "Existing chunk and embedding counts do not match."
            )
        retained_rows = [
            i for i, chunk_id in enumerate(self.chunk_ids)
            if chunk_id not in removed
        ]
        retained_embeddings = self.embeddings[retained_rows]
        retained_chunk_ids = [
            chunk_id for chunk_id in self.chunk_ids
            if chunk_id not in removed
        ]

        if new_chunks:
            contents = [
                (
                    "Document: "
                    + chunk.document.removeprefix(
                        "data/raw/vllm-0.10.1/"
                    )
                    + "\n\n"
                    + f"Context: {chunk.context}"
                    + "\n\n"
                    + f"Content: {chunk.content}"
                )
                for chunk in new_chunks
            ]
            new_embeddings = self.model.encode(
                contents,
                batch_size=256,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            if retained_embeddings.size:
                self.embeddings = np.vstack(
                    (retained_embeddings, new_embeddings)
                )
            else:
                self.embeddings = new_embeddings
        else:
            self.embeddings = retained_embeddings

        new_chunk_ids = [chunk.id for chunk in new_chunks]
        self.chunk_ids = retained_chunk_ids + new_chunk_ids
