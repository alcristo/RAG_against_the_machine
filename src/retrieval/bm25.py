"""Lexical retrieval implementation using the BM25 ranking function."""

import re
from math import log
from typing import Any, List, Set, Dict
import nltk
from nltk.stem import WordNetLemmatizer


class BM25:
    """Rank chunks against queries using BM25 term statistics."""

    def __init__(
        self,
        chunks: Dict[str, Dict[str, Any]],
        index: Dict[str, Dict[str, int]],
        document_lengths: Dict[str, int],
    ) -> None:
        """Initialize BM25 statistics and NLP resources."""

        self.chunks = chunks
        self.index = index
        self.lengths = document_lengths
        self.n = len(document_lengths)
        self.avgdl = sum(document_lengths.values()) / self.n

        nltk.download("wordnet", quiet=True)
        self.wnl = WordNetLemmatizer()

        self.idf_cache: Dict[str, float] = {}

    def tokenize_string(self, text: str) -> List[Any]:
        """Normalize text and lemmatize its alphanumeric tokens."""

        tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        result: List[Any] = []
        for token in tokens:
            result.append(token)

            # extract underscore-separated components
            if "_" in token:
                words = token.split("_")
                result.extend(self.wnl.lemmatize(word) for word in words)
            else:
                result.append(self.wnl.lemmatize(token))
        return result

    def tf(self, term: str, chunk_id: int,) -> int:
        """Return the frequency of a term in a chunk."""

        return self.index.get(term, {}).get(str(chunk_id), 0)

    def df(self, term: str) -> int:
        """Return the number of chunks containing a term."""

        return len(self.index.get(term, {}))

    def idf(self, term: str) -> float:
        """Return the cached inverse document frequency of a term."""

        if term not in self.idf_cache:
            df = self.df(term)

            self.idf_cache[term] = log(1 + (self.n - df + .5) / (df + .5))

        return self.idf_cache[term]

    def chunk_score(
        self,
        query_terms: Set[Any],
        chunk_id: int,
        k1: float = 1.5,
        b: float = .75
    ) -> float:
        """Compute the BM25 score for a chunk against query terms."""

        if b < 0 or b > 1:
            b = .75
        score = 0.
        for term in query_terms:
            f = self.tf(term, chunk_id)
            dl = self.lengths[str(chunk_id)]
            score += self.idf(term) * (
                f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avgdl))
            )
        return score

    def sorted_scores(
        self,
        query: str,
        k1: float = 1.5,
        b: float = .75
    ) -> Dict[int, float]:
        """Return chunk scores sorted from highest to lowest relevance."""

        if b < 0 or b > 1:
            b = .75
        query_terms = set(self.tokenize_string(query))

        # initialize every chunk
        scores = {
            int(chunk_id): 0. for chunk_id in self.lengths
        }

        for term in query_terms:

            postings = self.index.get(term)

            if not postings:
                continue

            idf = self.idf(term)

            for chunk_id, tf in postings.items():

                dl = self.lengths[chunk_id]

                denominator = tf + k1 * (1 - b + b * dl / self.avgdl)
                score = idf * tf * (k1 + 1) / denominator
                scores[int(chunk_id)] += score

        return dict(sorted(
            scores.items(), key=lambda x: (x[1], x[0]), reverse=True
        ))
