"""Expose RAG operations as a Fire-compatible CLI class."""

from .commands import (
    index,
    search,
    search_dataset,
    answer,
    answer_dataset,
    evaluate
)
from ..models import MinimalSearchResults, MinimalAnswer
import uvicorn


class CLI:
    """Provide command-line operations for indexing and RAG evaluation."""

    def index(self, max_chunk_size: int = 2000) -> None:
        """Index or incrementally update the source corpus."""

        index(max_chunk_size)

    def search(self, query: str, k: int) -> MinimalSearchResults:
        """Search for the chunks most relevant to a query."""

        return search(query, k)

    def search_dataset(
        self,
        dataset_path: str,
        k: int,
        save_directory: str
    ) -> None:
        """Search a JSON dataset and save the retrieved sources."""

        search_dataset(dataset_path, k, save_directory)

    def answer(self, query: str, k: int) -> MinimalAnswer:
        """Retrieve sources and generate an answer for a query."""

        return answer(query, k)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str
    ) -> None:
        """Generate answers for all questions in a search-results dataset."""

        answer_dataset(student_search_results_path, save_directory)

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str
    ) -> None:
        """Evaluate retrieved sources against a ground-truth dataset."""

        evaluate(dataset_path, student_search_results_path)

    def serve(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        reload: bool = False
    ) -> None:
        """Start the RAG API server"""

        uvicorn.run("src.api:app", host=host, port=port, reload=reload)
