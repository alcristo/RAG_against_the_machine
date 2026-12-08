"""Build and update an inverted lexical index for RAG chunks."""

from tqdm import tqdm
import nltk
from nltk.stem import WordNetLemmatizer
import re
from typing import Any, List, Dict, Tuple, Iterable


class Indexer:
    """Tokenize chunks and maintain term-to-chunk index mappings."""

    def __init__(self) -> None:
        """Initialize the WordNet lemmatizer used by the indexer."""

        nltk.download("wordnet", quiet=True)
        self.wnl = WordNetLemmatizer()

    def tokenize(self, text: str) -> List[Any]:
        """Normalize text and return its lemmatized alphanumeric tokens."""

        text = text.lower()
        tokens = re.findall(r"[a-zA-Z0-9_]+", text)
        result: List[Any] = []
        for token in tokens:
            result.append(self.wnl.lemmatize(token))

            # extract underscore-separated components
            if "_" in token:
                words = token.split("_")
                result.extend(self.wnl.lemmatize(word) for word in words)
        return result

    def build_index(
        self, chunks: List[Any], show_tqdm: bool = True
    ) -> Tuple[Dict[str, Dict[str, int]], Dict[int, int]]:
        """Build an inverted index and document-length map for chunks."""

        inverted_index: Dict[str, Dict[str, int]] = {}
        document_lengths: Dict[int, int] = {}
        bar: Iterable[Any] = []
        if show_tqdm:
            bar = tqdm(
                range(len(chunks)),
                desc="Indexing chunks",
                unit="ch"
            )
        else:
            bar = range(len(chunks))
        for i in bar:
            c = chunks[i]
            c_id = c.id
            text = (
                c.document.removeprefix("data/raw/vllm-0.10.1/")
                + "\n\n"
                + c.context
                + "\n\n"
                + c.content
            )
            tokens: List[str] = self.tokenize(text)
            document_lengths[c_id] = len(tokens)
            for token in tokens:
                if not inverted_index.get(token):
                    inverted_index[token] = {}
                if str(c_id) not in inverted_index[token]:
                    inverted_index[token][str(c_id)] = 0
                inverted_index[token][str(c_id)] += 1
        return dict(inverted_index), document_lengths

    def update_index(
        self,
        index: Dict[str, Dict[str, int]],
        lengths: Dict[int, int],
        new_chunks: List[Any]
    ) -> Tuple[Dict[str, Dict[str, int]], Dict[int, int]]:
        """Merge newly indexed chunks into existing index structures."""

        new_index, new_lengths = self.build_index(new_chunks, False)
        for k, v in new_index.items():
            if index.get(k):
                for c, t in new_index[k].items():
                    index[k].update({c: t})
            else:
                index[k] = v
        for ch, l in new_lengths.items():
            lengths.update({ch: l})
        return index, lengths
