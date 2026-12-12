"""Implement indexing, retrieval, answer, and evaluation commands."""

from ..chunking import (
    get_py_md_files,
    get_file_metadata,
    Chunk,
    get_python_units,
    get_markdown_units,
    assemble_chunks
)
from ..indexing import Indexer
from ..retrieval import BM25, SemanticSearch
from ..cache import QueryCache, AnswerCache
from ..answer import load_model, generate_rag_answer
from ..models import (
    MinimalSource,
    UnansweredQuestion,
    AnsweredQuestion,
    RagDataset,
    MinimalSearchResults,
    MinimalAnswer,
    StudentSearchResults,
    StudentSearchResultsAndAnswer
)
from tqdm import tqdm
from typing import Any, Dict, List, Tuple
import time
import json
import sys
import os


def _validate_index_size(max_chunk_size: int) -> bool:
    """Validate the requested chunk size and report invalid values."""

    if max_chunk_size < 500:
        print("max chunk size can't be lower than 500", file=sys.stderr)
        return False
    if max_chunk_size > 2000:
        print("max chunk size can't be greater than 2000", file=sys.stderr)
        return False
    return True


def _load_metadata() -> Dict[str, Any]:
    """Load existing index metadata, or return an empty mapping."""

    try:
        with open("data/processed/metadata.json") as f:
            return dict(json.load(f))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    except OSError as e:
        print(e, file=sys.stderr)
        return {}


def _detect_changes(
    old_metadata: Dict[str, Any],
    files: List[str],
    file_metadata: Dict[str, Any]
) -> Tuple[List[str], List[str], List[str]]:
    """Find modified, added, and removed corpus files."""

    additions: List[str] = []
    changes: List[str] = []
    deletions = [fn for fn in old_metadata["files"] if fn not in files]

    for fn in files:
        old_file = old_metadata["files"].get(fn)
        if old_file is None:
            additions.append(fn)
        elif old_file["hash"] != file_metadata[fn]["hash"]:
            changes.append(fn)

    return changes, additions, deletions


def _chunk_file(
    fn: str,
    start_id: int,
    max_chunk_size: int
) -> List[Chunk]:
    """Chunk one source file and assign it identifiers from start_id."""

    with open(fn) as f:
        source = f.read()
    units = (
        get_python_units(source)
        if fn.endswith(".py")
        else get_markdown_units(source)
    )
    return assemble_chunks(source, fn, units, start_id, max_chunk_size)


def _next_chunk_id(old_chunks: Dict[str, Dict[str, Any]]) -> int:
    """Return an unused chunk identifier for incremental indexing."""

    chunk_ids = [int(chunk_id) for chunk_id in old_chunks]
    return max(chunk_ids, default=-1) + 1


def _remove_chunks(
    chunk_ids: List[int],
    old_chunks: Dict[str, Dict[str, Any]],
    old_lengths: Dict[Any, int],
    old_index: Dict[str, Dict[str, int]]
) -> None:
    """Remove a file's chunks from all lexical index structures."""

    for chunk_id in chunk_ids:
        chunk_key = str(chunk_id)
        old_chunks.pop(chunk_key, None)
        old_lengths.pop(chunk_key, None)
        for term in list(old_index):
            old_index[term].pop(chunk_key, None)
            if not old_index[term]:
                old_index.pop(term)


def _load_index_data() -> Tuple[
    Dict[str, Dict[str, int]],
    Dict[str, Dict[str, Any]],
    Dict[Any, int]
]:
    """Load the serialized lexical index, chunks, and lengths."""

    with open("data/processed/index.json") as f:
        old_index = json.load(f)
    with open("data/processed/chunks.json") as f:
        old_chunks = json.load(f)
    with open("data/processed/document_length.json") as f:
        old_lengths = json.load(f)
    return old_index, old_chunks, old_lengths


def _print_elapsed(start: float, message: str) -> None:
    """Print elapsed time for an indexing operation."""

    elapsed = time.time() - start
    if elapsed < 60:
        print(f"{message} in {elapsed:.3f}s")
    else:
        print(f"{message} in {elapsed // 60}min {elapsed % 60:.3f}s")


def _remove_processed_files() -> None:
    """Best-effort cleanup after a failed index save."""

    for path in (
        "data/processed/chunks.json",
        "data/processed/index.json",
        "data/processed/document_length.json",
        "data/processed/embeddings.npy",
        "data/processed/metadata.json"
    ):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


def _save_full_index(
    chunks: List[Chunk],
    lexical_index: Dict[str, Dict[str, int]],
    document_lengths: Dict[Any, int],
    semantic_search: SemanticSearch,
    metadata: Dict[str, Any]
) -> bool:
    """Save a complete rebuilt index and return whether it succeeded."""

    try:
        chunk_dict: Dict[int, Dict[str, Any]] = {}
        for chunk in chunks:
            chunk.dump(chunk_dict)
        os.makedirs("data/processed", exist_ok=True)
        with open("data/processed/chunks.json", "w") as f:
            json.dump(chunk_dict, f, indent=2)
        with open("data/processed/index.json", "w") as f:
            json.dump(lexical_index, f, indent=2)
        with open("data/processed/document_length.json", "w") as f:
            json.dump(document_lengths, f, indent=2)
        semantic_search.save()
        with open("data/processed/metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        return True
    except (OSError, json.JSONDecodeError) as e:
        _remove_processed_files()
        print(e, file=sys.stderr)
        return False


def _save_incremental_index(
    old_chunks: Dict[str, Dict[str, Any]],
    old_index: Dict[str, Dict[str, int]],
    old_lengths: Dict[Any, int],
    old_metadata: Dict[str, Any],
    semantic_search: SemanticSearch
) -> bool:
    """Persist incremental index structures and embeddings."""

    try:
        with open("data/processed/chunks.json", "w") as f:
            json.dump(old_chunks, f, indent=2)
        with open("data/processed/index.json", "w") as f:
            json.dump(old_index, f, indent=2)
        with open("data/processed/document_length.json", "w") as f:
            json.dump(old_lengths, f, indent=2)
        semantic_search.save()
        with open("data/processed/metadata.json", "w") as f:
            json.dump(old_metadata, f, indent=2)
        return True
    except (OSError, json.JSONDecodeError) as e:
        _remove_processed_files()
        print(e, file=sys.stderr)
        return False


def _chunks_from_saved_data(
    old_chunks: Dict[str, Dict[str, Any]],
    max_chunk_size: int
) -> List[Chunk]:
    """Reconstruct Chunk objects for semantic embedding generation."""

    chunks: List[Chunk] = []
    for chunk_id, metadata in old_chunks.items():
        fn = metadata["file"]
        with open(fn) as f:
            source = f.read()
        start = metadata["start_index"]
        end = metadata["end_index"]
        chunks.append(Chunk(
            int(chunk_id), fn, source[start:end], start, end,
            metadata["context"], max_chunk_size
        ))
    return chunks


def _build_full_index(
    max_chunk_size: int,
    files: List[str],
    file_metadata: Dict[str, Any]
) -> None:
    """Chunk, index, embed, and save the complete corpus."""

    indexer = Indexer()
    chunks: List[Chunk] = []
    try:
        for fn in tqdm(files, desc="Chunking files", unit="f"):
            chunks.extend(_chunk_file(fn, len(chunks), max_chunk_size))
    except OSError as e:
        print(e, file=sys.stderr)
        return

    for chunk in chunks:
        file_metadata[chunk.document]["chunks"].append(chunk.id)

    lexical_index, document_lengths = indexer.build_index(chunks)

    semantic_search = SemanticSearch(chunks)
    semantic_search.generate_embeddings()

    metadata = {"chunk_size": max_chunk_size, "files": file_metadata}
    _save_full_index(
        chunks, lexical_index, document_lengths,
        semantic_search, metadata
    )


def _update_index(
    max_chunk_size: int,
    old_metadata: Dict[str, Any],
    files: List[str],
    file_metadata: Dict[str, Any]
) -> None:
    """Incrementally apply corpus changes and rebuild derived data."""

    changes, additions, deletions = _detect_changes(
        old_metadata, files, file_metadata
    )
    if not any((changes, additions, deletions)):
        print("no changes were detected")
        return

    QueryCache().clear()
    print(
        "corpus has changed: "
        f"{len(changes)} modified files, "
        f"{len(additions)} new files, "
        f"{len(deletions)} removed files"
    )
    print(f"Additions: {additions}")
    print(f"Changes: {changes}")
    print(f"Deletions: {deletions}")

    try:
        old_index, old_chunks, old_lengths = _load_index_data()
    except (OSError, json.JSONDecodeError) as e:
        print(e, file=sys.stderr)
        return

    indexer = Indexer()
    semantic_search = SemanticSearch()
    try:
        semantic_search.load()
    except (OSError, json.JSONDecodeError, ValueError) as e:
        print(e, file=sys.stderr)
        return

    removed_embedding_ids: List[int] = []
    new_chunks_to_embed: List[Chunk] = []

    for fn in tqdm(deletions, desc="De-indexing removed files", unit="f"):
        chunk_ids = old_metadata["files"][fn].get("chunks", [])
        removed_embedding_ids.extend(chunk_ids)
        _remove_chunks(chunk_ids, old_chunks, old_lengths, old_index)
        old_metadata["files"].pop(fn, None)

    for fn in tqdm(additions, desc="Indexing new files", unit="f"):
        next_id = _next_chunk_id(old_chunks)
        new_chunks = _chunk_file(fn, next_id, max_chunk_size)
        try:
            fresh_metadata = get_file_metadata([fn])[fn]
        except OSError as e:
            print(e, file=sys.stderr)
            return
        fresh_metadata["chunks"] = [chunk.id for chunk in new_chunks]
        old_metadata["files"][fn] = fresh_metadata
        chunk_dict: Dict[int, Dict[str, Any]] = {}
        for chunk in new_chunks:
            chunk.dump(chunk_dict)
        for key, value in chunk_dict.items():
            old_chunks[str(key)] = value
        indexer.update_index(old_index, old_lengths, new_chunks)
        new_chunks_to_embed.extend(new_chunks)

    for fn in tqdm(changes, desc="Re-indexing modified files", unit="f"):
        old_chunk_ids = old_metadata["files"][fn].get("chunks", [])
        removed_embedding_ids.extend(old_chunk_ids)
        _remove_chunks(old_chunk_ids, old_chunks, old_lengths, old_index)
        next_id = _next_chunk_id(old_chunks)
        new_chunks = _chunk_file(fn, next_id, max_chunk_size)
        try:
            fresh_metadata = get_file_metadata([fn])[fn]
        except OSError as e:
            print(e, file=sys.stderr)
            return
        fresh_metadata["chunks"] = [chunk.id for chunk in new_chunks]
        old_metadata["files"][fn] = fresh_metadata
        chunk_dict = {}
        for chunk in new_chunks:
            chunk.dump(chunk_dict)
        for key, value in chunk_dict.items():
            old_chunks[str(key)] = value
        indexer.update_index(old_index, old_lengths, new_chunks)
        new_chunks_to_embed.extend(new_chunks)

    semantic_search.update_embeddings(
        removed_embedding_ids,
        new_chunks_to_embed
    )

    _save_incremental_index(
        old_chunks, old_index, old_lengths,
        old_metadata, semantic_search
    )


def index(max_chunk_size: int = 2000) -> None:
    """Index the source corpus or incrementally update existing index files."""

    if not _validate_index_size(max_chunk_size):
        return

    old_metadata = _load_metadata()
    files = get_py_md_files("data/raw")
    try:
        file_metadata = get_file_metadata(files)
    except OSError as e:
        print(e, file=sys.stderr)
        return

    if old_metadata and old_metadata.get("chunk_size") == max_chunk_size:
        _update_index(max_chunk_size, old_metadata, files, file_metadata)
    else:
        _build_full_index(max_chunk_size, files, file_metadata)


def _rrf(
    lex_rank: List[int],
    sem_rank: List[int],
    semantic_weight: float = 0.1,
    rrf_constant: int = 60
) -> List[Tuple[float, int]]:
    """Fuse lexical and semantic rankings using weighted RRF."""

    if not 0 <= semantic_weight <= 1:
        raise ValueError("semantic_weight must be between 0 and 1")

    scores: Dict[int, float] = {}

    for rank, chunk_id in enumerate(sem_rank, start=1):
        scores[chunk_id] = (
            scores.get(chunk_id, 0)
            + semantic_weight / (rrf_constant + rank)
        )

    lexical_weight = 1 - semantic_weight

    for rank, chunk_id in enumerate(lex_rank, start=1):
        scores[chunk_id] = (
            scores.get(chunk_id, 0)
            + lexical_weight / (rrf_constant + rank)
        )

    return sorted(
        [(score, chunk_id) for chunk_id, score in scores.items()],
        key=lambda x: (-x[0], x[1])
    )


def search(query: str, k: int = 5) -> MinimalSearchResults:
    """Retrieve the top source spans for a text query."""

    if k <= 0 or k > 50:
        raise SystemExit(f"invalid k value: {k}; 0 < k ≤ 50")
    if not query:
        raise SystemExit("empty question")
    question = UnansweredQuestion(question=query)
    results = MinimalSearchResults(
        question_id=question.question_id,
        question=question.question,
        retrieved_sources=[]
    )

    # load cache
    cache = QueryCache()
    cached_chunk_ids = cache.get(question.question.lower(), k)
    if cached_chunk_ids is not None:
        hybrid_ranks = cached_chunk_ids
        try:
            current_file = "data/processed/chunks.json"
            with open(current_file) as f:
                chunks = json.load(f)
        except OSError as e:
            raise SystemExit(e)
        for i in hybrid_ranks:
            source = MinimalSource(
                file_path=chunks[str(i)]['file'],
                first_character_index=chunks[str(i)]['start_index'],
                last_character_index=chunks[str(i)]['end_index']
            )
            results.retrieved_sources.append(source)
        return results

    # not in cache
    try:
        current_file = "data/processed/chunks.json"
        with open(current_file) as f:
            chunks = json.load(f)
        current_file = "data/processed/document_length.json"
        with open(current_file) as f:
            dls = json.load(f)
        current_file = "data/processed/index.json"
        with open(current_file) as f:
            index = json.load(f)
    except OSError as e:
        raise SystemExit(e)

    lex_scorer = BM25(chunks, index, dls)
    lex_scores = lex_scorer.sorted_scores(question.question, k)

    sem_scorer = SemanticSearch()
    sem_scorer.load()
    sem_scores = sem_scorer.search(question.question)

    lex_ranks: List[int] = [x for x in lex_scores.keys()]
    sem_ranks: List[int] = [int(y["chunk"]) for y in sem_scores]
    hybrid_ranks = [
        chunk_id for _, chunk_id in _rrf(lex_ranks, sem_ranks)[:k]
    ]

    # add query to cache
    cache.set(question.question.lower(), k, hybrid_ranks)
    cache.save()

    for i in hybrid_ranks:
        source = MinimalSource(
            file_path=chunks[str(i)]['file'],
            first_character_index=chunks[str(i)]['start_index'],
            last_character_index=chunks[str(i)]['end_index']
        )
        results.retrieved_sources.append(source)

    return results


def search_dataset(
    dataset_path: str,
    k: int,
    save_directory: str
) -> None:
    """Search every question in a JSON dataset and save search results."""

    if not 0 < k <= 50:
        print(f"invalid k value: {k}; 0 < k ≤ 50", file=sys.stderr)
        return
    try:
        current_file = "data/processed/chunks.json"
        with open(current_file) as f:
            chunks = json.load(f)
        current_file = "data/processed/document_length.json"
        with open(current_file) as f:
            dls = json.load(f)
        current_file = "data/processed/index.json"
        with open(current_file) as f:
            index = json.load(f)
        with open(dataset_path) as f:
            rag_questions_list = json.load(f)["rag_questions"]
        rag_questions = [UnansweredQuestion(
            question_id=q["question_id"],
            question=q["question"]
        ) for q in rag_questions_list]
    except OSError as e:
        print(e, file=sys.stderr)
        return
    try:
        with open(save_directory, "a") as f:
            pass
    except FileNotFoundError:
        pass
    except PermissionError as e:
        print(e, file=sys.stderr)
        return
    lex_searcher = BM25(chunks, index, dls)
    sem_searcher = SemanticSearch()
    sem_searcher.load()
    results = StudentSearchResults(search_results=[], k=k)
    rag_dataset = RagDataset(rag_questions=rag_questions)
    questions = rag_dataset.rag_questions
    query_embeddings = sem_searcher.encode_queries(
        [q.question for q in questions]
    )
    cache = QueryCache()
    for question, query_embedding in tqdm(
        zip(questions, query_embeddings),
        total=len(questions),
        desc="Searching sources",
        unit="q"
    ):
        # check cache
        cached_chunk_ids = cache.get(question.question.lower(), k)
        if cached_chunk_ids is not None:
            hybrid_ranks = cached_chunk_ids
            sources: List[MinimalSource] = []
            for i in hybrid_ranks:
                sources.append(MinimalSource(
                    file_path=chunks[str(i)]['file'],
                    first_character_index=chunks[str(i)]['start_index'],
                    last_character_index=chunks[str(i)]['end_index']
                ))
            results.search_results.append(MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources
            ))
            continue

        lex_scores = lex_searcher.sorted_scores(question.question)
        sem_scores = sem_searcher.search_embeddings(query_embedding)
        lex_ranks = [x for x in lex_scores.keys()]
        sem_ranks = [int(y["chunk"]) for y in sem_scores]
        hybrid_ranks = [
            chunk_id for _, chunk_id in _rrf(lex_ranks, sem_ranks)[:k]
        ]
        cache.set(question.question.lower(), k, hybrid_ranks)
        sources = []
        for i in hybrid_ranks:
            sources.append(MinimalSource(
                file_path=chunks[str(i)]['file'],
                first_character_index=chunks[str(i)]['start_index'],
                last_character_index=chunks[str(i)]['end_index']
            ))
        results.search_results.append(MinimalSearchResults(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=sources
        ))
    cache.save()

    # save search results
    try:
        os.makedirs("/".join(save_directory.split('/')[:-1]), exist_ok=True)
        with open(save_directory, 'w') as f:
            f.write(results.model_dump_json(indent=2))
    except OSError as e:
        print(e)
        return


def answer(
    query: str,
    k: int = 5,
    model: Any = None,
    tokenizer: Any = None
) -> MinimalAnswer:
    """Retrieve sources and generate a grounded answer for one query."""

    sources = search(query, k)

    cache = AnswerCache()
    question = UnansweredQuestion(question=query)
    if cache.get(query, sources.retrieved_sources) is not None:
        answer = MinimalAnswer(
            question_id=question.question_id,
            question=query,
            retrieved_sources=sources.retrieved_sources,
            answer=str(cache.get(query, sources.retrieved_sources))
        )
        return answer

    if not model or not tokenizer:
        print("Loading model...")
        model, tokenizer = load_model()
        print("Loaded model.")
    print("Generating answer...")
    answer = generate_rag_answer(sources, model, tokenizer)

    cache.set(query, sources.retrieved_sources, answer.answer)
    cache.save()

    return answer


def answer_dataset(
    student_search_results_path: str,
    save_directory: str,
    model: Any = None,
    tokenizer: Any = None
) -> None:
    """Generate answers for all questions in saved search results."""

    try:
        with open(save_directory) as f:
            pass
    except FileNotFoundError:
        pass
    except OSError as e:
        print(e, file=sys.stderr)
        return
    try:
        with open(student_search_results_path) as f:
            results = StudentSearchResults.model_validate_json(f.read())
    except (OSError, IndexError, json.JSONDecodeError) as e:
        print(e, file=sys.stderr)
        return
    k = results.k
    if not 0 < k <= 50:
        print(f"invalid k value: {k}; 0 < k ≤ 50", file=sys.stderr)
        return
    if not model or not tokenizer:
        print("Loading model...")
        model, tokenizer = load_model()
        print("Loaded model.")
    answered_results: List[MinimalAnswer] = []
    cache = AnswerCache()
    for r in tqdm(
        results.search_results,
        desc="Answering questions",
        unit="q"
    ):
        if cache.get(r.question, r.retrieved_sources) is not None:
            answer = MinimalAnswer(
                question_id=r.question_id,
                question=r.question,
                retrieved_sources=r.retrieved_sources,
                answer=str(cache.get(r.question, r.retrieved_sources))
            )
            answered_results.append(answer)
            continue
        try:
            answer = generate_rag_answer(r, model, tokenizer)
            answered_results.append(answer)
            cache.set(r.question, r.retrieved_sources, answer.answer)
        except BaseException as e:
            print(r.question)
            print(e)
            return
    final_results = StudentSearchResultsAndAnswer(
        search_results=answered_results, k=k
    )
    cache.save()
    try:
        os.makedirs("/".join(save_directory.split('/')[:-1]), exist_ok=True)
        with open(save_directory, 'w') as f:
            f.write(final_results.model_dump_json(indent=2))
    except OSError as e:
        print(e)
        return


def _recall_at_k(
    retrieved_chunks: List[MinimalSource],
    ground_truth: List[MinimalSource],
    k: int
) -> float:
    """Calculate recall by checking for overlapping source spans."""

    retrieved = retrieved_chunks[:k]

    if not ground_truth:
        return 0.0

    relevant_spans_retrieved = 0

    for gt in ground_truth:

        for chunk in retrieved:

            if chunk.file_path != gt.file_path:
                continue

            # Check interval intersection
            overlaps = (
                chunk.first_character_index < gt.last_character_index
                and chunk.last_character_index > gt.first_character_index
            )

            # binary span relavance: overlaps with one ground-truth interval
            if overlaps:
                relevant_spans_retrieved += 1
                break

    return relevant_spans_retrieved / len(ground_truth)


def evaluate(dataset_path: str, student_search_results_path: str) -> None:
    """Evaluate student retrieval results against a ground-truth dataset."""

    try:
        with open(dataset_path) as f:
            real = RagDataset.model_validate_json(f.read())
        with open(student_search_results_path) as f:
            user = StudentSearchResults.model_validate_json(f.read())
    except (OSError, IndexError, json.JSONDecodeError) as e:
        print(e, file=sys.stderr)
        return

    ground_truth = real.rag_questions
    user_sources = user.search_results

    if not ground_truth:
        print("Dataset contains no questions", file=sys.stderr)
        return

    # check sources are valid
    for question in user_sources:
        try:
            for source in question.retrieved_sources:
                start = source.first_character_index
                end = source.last_character_index
                assert end - start <= 2000
        except AssertionError:
            print(
                f"Source {source.file_path}[{start}:{end}] "
                f"has a length of {end - start} "
                "which is more than the limit of 2000 characters"
            )
            print("Student data is valid: False")
            print("Student search results are not valid")
            print(False)
            return

    ks = (1, 3, 5, 10)
    n_questions = len(ground_truth)
    recall: Dict[str, float] = {}

    for k in ks:
        scores = []
        for i, q in enumerate(ground_truth):
            if isinstance(q, AnsweredQuestion):
                scores.append(_recall_at_k(
                    user_sources[i].retrieved_sources,
                    q.sources,
                    k
                ))
        print(f"Recall@{k}: {sum(scores) / n_questions * 100:.1f}%")
        recall[f"recall@{k}"] = sum(scores) / n_questions

    print(recall)
