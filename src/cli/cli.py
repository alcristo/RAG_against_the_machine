from .commands import (
    index,
    search,
    search_dataset,
    answer,
    answer_dataset,
    evaluate
)
from ..models import MinimalSearchResults, MinimalAnswer


class CLI:

    def index(self, max_chunk_size: int = 2000) -> None:
        index(max_chunk_size)

    def search(self, query: str, k: int) -> MinimalSearchResults | None:
        return search(query, k)

    def search_dataset(
        self,
        dataset_path: str,
        k: int,
        save_directory: str
    ) -> None:
        search_dataset(dataset_path, k, save_directory)

    def answer(self, query: str, k: int) -> MinimalAnswer:
        return answer(query, k)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str
    ) -> None:
        answer_dataset(student_search_results_path, save_directory)

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str
    ) -> None:
        evaluate(dataset_path, student_search_results_path)
