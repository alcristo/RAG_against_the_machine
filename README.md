*This project has been created as part of the 42 curriculum by [alcristo](https://github.com/alcristo)*

# RAG against the machine

Overview

RAG against the machine is a Retrieval-Augmented Generation pipeline developed in Python as part of the 42 curriculum.

The project implements a complete RAG workflow, including document chunking, hybrid retrieval, semantic embeddings, incremental indexing, caching and LLM-based answer generation.

Key features
Hybrid retrieval: BM25 lexical search combined with semantic retrieval using dense embeddings.
Incremental indexing: Only modified, added or deleted documents are processed when updating the corpus.
Query and answer caching: Avoids unnecessary retrieval and generation operations.
LLM integration: Uses Qwen3-0.6B to generate answers grounded in retrieved sources.
HTTP API: Exposes the retrieval and answer-generation functionalities through FastAPI.
Technology stack

Python · Qwen3-0.6B · Sentence Transformers · NumPy · NLTK · FastAPI · Pydantic · uv

## Description

In this project, a small LLM has to answer a set of questions. One can train an AI to do that, but once the information it knows has changed, the model is obsolete, and it will need to be trained again. Such process is expensive, so it would be inefficient to keep an AI updated. However, there is a better way to do that: the AI gets access to an information source, takes some relevant sources and uses them to generate the answer.

The method described above is called *Retrieval Augmented Generation*, and it's used to enhance the answers made by an LLM. This project consists of making a full RAG pipeline, from preparing the sources to generating an answer from such sources.

### System Architecture

Retrieval-Augmented Generation consists of several steps:

- Chunking: a file database, called `corpus`, is divided into chunks. Such chunks should have semantic sense; in other words, the content in the chunk has to be coherent.
- Indexing (+ embedding): when all files have been divided, a lexical index is generated. Such index contains a word and all the times appearing in each chunk. Semantic embeddings for each chunk may be generated too, in order to search with natural language.
- Retrieval: when a question is asked, lexical and semantic algorithms search the $k$ most relevant chunks, which should contain the answer.
- Generation: a LLM uses the previously retrieved chunks to generate an answer to the question.

```mermaid
flowchart TD
    subgraph INGESTION["1. Document Ingestion"]
        A["Source Files"] --> B{"File Type"}
        B -->|Python| C["Python Chunker"]
        B -->|Markdown| D["Markdown Chunker"]
        C --> E["Document Chunks"]
        D --> E
    end

    subgraph INDEXING["2. Indexing"]
        E --> F["BM25 Index"]
        E --> G["Static Embedder"]
        G --> H["NumPy Vector Index"]
        I["Incremental Indexing"] -.-> F
        I -.-> H
    end

    subgraph RETRIEVAL["3. Hybrid Retrieval"]
        J["User Query"] --> K{"Query Cache"}
        K -->|Cache Miss| L["BM25 Retrieval"]
        K -->|Cache Miss| M["Semantic Retrieval"]
        M --> N["NumPy Dot Product"]
        L --> O["Reciprocal Rank Fusion"]
        N --> O
        O --> P["Ranked Results"]
    end

    subgraph GENERATION["4. Answer Generation"]
        P --> Q["Context Construction"]
        Q --> R["Qwen3-0.6B"]
        R --> S["Generated Answer"]
        S --> T["Answer Cache"]
    end

    T --> U["Response to User"]
    K -->|Cache Hit| U

```

### Chunking strategy

A LLM can't just open a file, read it and try to guess whether the file is relevant to answer the question or not. It must get the most relevant lines regarding the answer from a set of many files that contain many more lines.

In order to get these relevant lines, the files must be divided in chunks. Such chunks must not have more than a certain size. This project forbids the generation of chunks larger than 2000 characters.

The chunking strategy depends on the file format. This project implemented chunking strategies for Python code (`.py` files) and Markdown (`.md` files). Additionally, `.txt` files were chunked using the Markdown strategy.

- Chunks from Python code files are built using the AST default library. The code is divided in units composed of classes, functions and any other instance are recursively created.
- Chunks from Markdown files are built using the `markdown-it-py` library. The file is then divided in units representing individual Markdown blocks (paragraphs, code or HTML fences, tables, ordered/bullet lists or quote blocks).
- For each file, the chunks are assembled from their respective units until the maximum character size is about to be reached. Oversized units are divided into smaller units according to the last newline from the unit start if it is inside the given maximum chunk size. Chunks that are not the first one in the file usually have an overlap of one unit for contextual preservation.

After chunking, the lexical index is built and the semantic embeddings are generated:

- In order to build the lexical index, the RegEx (`re`) and Natural Language Toolkit (`nltk`) packages were used. According to the index, a word is a sequence of characters, numbers and underscores. All words are saved in lowercase and lemmatized using `nltk.stem.WordNetLemmatizer`, and snake_case words are saved and then separated into their words, which are saved too.
- Semantic embeddings are generated with a static embedder due to the amount of time a normal LLM takes to embed the contents of a chunk.
- For both index and embeddings, the file name and some context (classes, functions, headings, etc.) were added to the contents (only for indexing purposes, not inside the actual chunk contents) in order to improve successful retrieval.

When the lexical index and semantic embeddings have been generated, the following files are saved:

- The chunks, containing the file name, a context and the start and end character indices.
- The document lengths, with the number of words contained by each chunk.
- The semantic embeddings, in a `.npy` file.
- The lexical index: a Python dictionary whose keys are the words, and whose values are dictionaries with chunk IDs and coincidences in such chunks.
- File metadata, with the chunk size and file hashes with their chunks. Useful for incremental indexing.

#### Incremental indexing

Each time the corpus is changed, both lexical index and semantic embeddings are outdated, so they need to be updated, usually rebuilding both from scratch. However, incremental indexing speeds this process up by updating only the files that have changed in any way. This is detected by the file hashes in the aforementioned metadata file. The process of managing these files is different depending on the change:

- Added files: new chunks, with IDs starting from the next to the former highest one, are added to the index, document lengths and embeddings. The new embeddings are stacked with the old ones.
- Deleted files: the chunk IDs related to those files are removed from the lexical index and document lengths. The embeddings corresponding to such files are ignored.
- Changed files: They are detected using the file hash from the metadata file. The old IDs corresponding to the chunks in those files are removed and new ones are generated with the aforementioned method.

If the `max_chunk_size` is different to the one used for indexing, the index and embeddings are rebuilt from scratch.

### Retrieval method

When a search query is introduced, both lexical and semantic search methods are used to fuse them and get the $k$ chunks with the highest reciprocal rank fusion (RRF) score.

#### Lexical search: BM25

Information retrieval has two fundamental concepts:

- Term frequency (TF): the number of times a term appears in a document.
- Inverse Document Frequency (IDF): the rarity of a term in a set of documents:

$$
IDF(q) = \ln \left( \frac{N - n(q) + 0.5}{n(q) + 0.5} + 1 \right)
$$

- $N$: Total number of documents in the collection.
- $n(q)$: number of documents containing the term $q$.

A fairly good retrieval algorithm is the $\text{TF-IDF} = TF · IDF$. This method favors terms that appear in few documents, but that are repeated within a document. So, tf-idf tends to filter out common terms.

The Ok BM25 algorithm is one of the most used search engine algorithms. The BM25 score of a document $D$ matching a query $Q$ is:

$$
score(D, Q) = \sum_{q \epsilon Q} IDF(q) \frac{TF(q,D)(k_1 + 1)}{TF(q,D) + k_1 (1 - b + b \frac{|D|}{avgdl})}
$$

- $|D|$: D length in words.
- $avgdl$: Average document length (in terms) in the text collection.
- $k_1$: a free parameter that favors term repetition. Usually $k_1 = \left[ 1.2, 2.0\right]$.
- $b$ a free parameter that punishes long documents. Usually $b = 0.75$.

Unlike tf-idf, BM25 gives a fair weight to all documents via document length normalization and term frequency saturation, giving more relevant search results.

#### Semantic embeddings

The semantic embeddings of a text are, essentially, a multi-dimensional vector, with each dimension representing a context. In geometry, the cosine component of the dot product acknowledges whether two vectors point in the same or in the opposite direction ($\cos \theta = \pm 1; \theta = 0;180º$), or are pointing in orthogonal directions ($\cos \theta = 0; \theta = 90º$). So, the dot product of the semantic embeddings of two strings would acknowledge whether both strings are related or not.

This way, the dot product, as cosine similarity, of the normalized chunk embeddings and the query embeddings tells us whether the chunk contains the information the question is asking or not:

$$
\vec u · \vec v = | \vec u | | \vec v | \cos \theta \rightarrow \cos \theta = \frac {\vec u · \vec v}{| \vec u | | \vec v |}
$$

#### Reciprocal Rank Fusion

Due to the implementation of both lexical and semantic search methods were used to score chunks, reciprocal rank fusion (RRF) was implemented. RRF takes the lexical and semantic ranks of a chunk $i$ and combines them in a fused rank according to a weight $w$:

$$
RRF(i) = \frac{w}{k + r^{lex}_i} + \frac{1 - w}{k + r^{sem}_i}
$$

- $k$ acknowledges how much the top places are worth. Normally, $k = 60$.
- $r^{lex}_i$ and $r^{sem}_i$ are the lexical and semantic ranks of chunk $i$.

The LLM used for this project is Qwen3-0.6B, and it was given a system prompt to make it answer only with the information in the chunks.

#### Cache

As said before, the lexical index, semantic embeddings and all other files generated during indexing are persisted in `data/processed/`. This way, retrieval is faster due to not building the index again.

Query cache was implemented to speed up repeated queries. At every query, the function checks whether that question had been asked before, and if it was asked with the amount of requested sources. If it was asked with a number of sources lower than the one in the cache, it will take such answers and skip the whole search algorithm.

Answer cache was also implemented to speed up generation of answers to repeated questions. It saves the answer bound to the SHA256 combination of the question and the list of retrieved sources.

Query and answer caches are erased every time the index changes or is rebuilt.

### Performance analysis

Minimal `recall@5` must be above 50% for Python code and 80% for Markdown. This project achieves 81.8% for Python code and 87% for Markdown.

| Recall@k | Python | Markdown |
| - | - | - |
| 1 | 52.5% | 60% |
| 3 | 68.7% | 78% |
| 5 | 81.8% | 87% |
| 10 | 85.9% | 91% |

Indexing the database, along with the generation of the semantic embeddings, takes about 45 seconds, while retrieval takes about 30 seconds with 200 queries.

### Design decisions

Indexing depends on RegEx, so the recall scores depended on how were the words split. Originally, snake_case splitting was implemented. However, other methods were explored:

| Configuration | Recall@5 (Markdown) |
| - | - |
| Original implementation | 83% |
| Improved hyphen regex | 86% |
| Lemmatization | 87% |
| CamelCase splitting | 85% |

In the end, it was decided to implement snake_case splitting (conserving the original word) with lemmatization.

Finding an optimal chunk size would help improve the recall scores.

| Chunk size | Number of chunks | Recall@5 (Python) | Recall@5 (Markdown) |
| - | - | - | - |
| 500  | 57084 | 80.8% | 81% |
| 700  | 45080 | 80.8% | 82% |
| 1000 | 36626 | 78.8% | 82% |
| 1200 | 33508 | 79.8% | 84% |
| 1500 | 30716 | 80.8% | 84% |
| 1700 | 29448 | 77.8% | 85% |
| 2000 | 28140 | 81.8% | 87% |

2000 characters were chosen as default `max_chunk_size`.

Semantic weight was also optimized for better recall scores:

| $w$ | Recall@5 (Python) | Recall@5 (Markdown) |
| - | - | - |
| 0.05 | 81.8% | 84% |
| 0.1 | 81.8% | 87% |
| 0.2 | 76.8% | 86% |
| 0.5 | 70.7% | 69% |
| 1 | 47.5% | 49% |

The best recalls were given for a 10% of semantic weight for the chosen corpus. This happens because the corpus consists mostly about code, so normally the word itself may be more important than the semantic context.

### Challenges faced

Choosing a LLM for generating the semantic embeddings that had a good balance between generation time and the recall score was one of the challenges faced in this project. The suggested model, `all-MiniLM-L6-v2`, had good recall@k scores, although the generation time exceeded the 5 minutes. In the end, the model `static-retrieval-mrl-v1` was used because of its good recall@5 for Markdown and, because it was a static model, it was fast enough to comply with the 5 minutes ingestion time.

Testing answers for the whole dataset took much time (about an hour) in the usual computers, so I decided to create a script that picks a number of random questions (5 or 10), so then I could call `search_dataset` to retrieve the sources and answer them with `answer_dataset`.

Tuning the parameters in the pipeline was tedious because there was a handful of them with varying ranges. The most problematic was the semantic weight, which gave the best results being $0.1$. Due to the corpus nature, made primarily of source code, technical documentation and configuration files, lexical matching was crucial to get good recall@k values. If the corpus was made of scientific articles or educational material relevant information may be explained through different vocabularies, so semantic weight may be higher.

## Instructions

This project runs with Python 3.10 and higher. `uv` is required for package management.

### Hardware requirements

This project runs with CPU-only; no GPU is required. All measures mentioned in were run with an Intel-i5 CPU and 8GiB of RAM.

### Installation

To install the dependencies, run:

```bash
make install
```

LLMs usually occupy too much space to be in a home directory. If you have limited space in your home directory but have access to another directory with more space, run:

```bash
export HF_HOME=<route to such directory>
```

To index the corpus, run:

```bash
uv run python3 -m src index --max_chunk_size [int]
```

To search sources for a question, run:

```bash
uv run python3 -m src search --query [question] -k [int]
```

To search sources for a dataset of questions, run:

```bash
uv run python3 -m src search_dataset --dataset_path [path] -k [int] --save_directory [path]
```

To make an LLM answer a question, run:

```bash
uv run python3 -m src answer --query [question] -k [int]
```

To make an LLM answer a set of questions using the sources obtained in `search_dataset`, run:

```bash
uv run python3 -m src answer_dataset --student_search_results_path [path] --save_directory [path]
```

To evaluate the recall@k scores of a set of sources, run:

```bash
uv run python3 -m src evaluate --student_search_results_path [path] --dataset_path [path]
```

### API

This project implements a small HTTP API with two endpoints for searching sources for a question and answering it. To use it, run one of these commands:

```bash
uv run python3 -m src serve
```

Then, search in your browser:

```
http://127.0.0.1:8000/docs
```

The API has two endpoints:

| Method |  Endpoint |            Function             |
|--------|-----------|---------------------------------|
|  POST  | `/search` |   Retrieve relevant sources     |
|  POST  |   `/ask`  | Generate an answer after search |

### Example usage

Index the database with a custom maximum chunk size:

```bash
uv run python3 -m src index --max_chunk_size 1500
```

Search sources for a question:

```bash
uv run python3 -m src search --query "How to configure OpenAI server?" -k 5
```

```
data/raw/vllm-0.10.1/examples/online_serving/openai_chat_completion_with_reasoning.py [107,674]
data/raw/vllm-0.10.1/examples/online_serving/openai_chat_completion_client_with_tools_required.py [107,565]
data/raw/vllm-0.10.1/examples/online_serving/openai_transcription_client.py [107,710]
data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md [0,959]
data/raw/vllm-0.10.1/docs/getting_started/quickstart.md [8117,9305]
```

Answer a question:

```bash
uv run python3 -m src answer --query "How to configure OpenAI server?" -k 5
```

```
data/raw/vllm-0.10.1/examples/online_serving/openai_chat_completion_with_reasoning.py [107,674]
data/raw/vllm-0.10.1/examples/online_serving/openai_chat_completion_client_with_tools_required.py [107,565]
data/raw/vllm-0.10.1/examples/online_serving/openai_transcription_client.py [107,710]
data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md [0,959]
data/raw/vllm-0.10.1/docs/getting_started/quickstart.md [8117,9305]

To configure the OpenAI server, ensure you start the vLLM server with the appropriate API server address and set your API key and base URL accordingly. For example, use the command `vllm serve openai/whisper-large-v3` to start the server for audio transcription.
```

Answer a question in the API:

```bash
uv run python3 -m src serve
```

Then, in the `/ask` endpoint:

```
query       How to configure OpenAI server?

k           5
```

```json
{
  "question_id": "27fc1363-d5fa-4932-9d38-d2adcd895c49",
  "question": "How to configure OpenAI server?",
  "retrieved_sources": [
    {
      "file_path": "data/raw/vllm-0.10.1/examples/online_serving/openai_chat_completion_with_reasoning.py",
      "first_character_index": 107,
      "last_character_index": 674
    },
    {
      "file_path": "data/raw/vllm-0.10.1/examples/online_serving/openai_chat_completion_client_with_tools_required.py",
      "first_character_index": 107,
      "last_character_index": 565
    },
    {
      "file_path": "data/raw/vllm-0.10.1/examples/online_serving/openai_transcription_client.py",
      "first_character_index": 107,
      "last_character_index": 710
    },
    {
      "file_path": "data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md",
      "first_character_index": 0,
      "last_character_index": 959
    },
    {
      "file_path": "data/raw/vllm-0.10.1/docs/getting_started/quickstart.md",
      "first_character_index": 8117,
      "last_character_index": 9305
    }
  ],
  "answer": "To configure the OpenAI server, ensure you start the vLLM server with the appropriate API server address and set your API key and base URL accordingly. For example, use the command `vllm serve openai/whisper-large-v3` to start the server for audio transcription."
}
```

## Resources

- [Okapi BM25 - Wikipedia](https://en.wikipedia.org/wiki/Okapi_BM25)
- [ast — Abstract Syntax Trees &#8212; Python 3.10.22 documentation](https://docs.python.org/3.10/library/ast.html)
- [markdown-it-py &#8212; markdown-it-py](https://markdown-it-py.readthedocs.io/en/latest/)
- [Qwen/Qwen3-0.6B · Hugging Face](https://huggingface.co/Qwen/Qwen3-0.6B)
- [sentence-transformers/static-retrieval-mrl-en-v1 · Hugging Face](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1)
- [GitHub - vllm-project/vllm at v0.10.1 · GitHub](https://github.com/vllm-project/vllm/tree/v0.10.1), used as the test corpus for this project.
- 42 for the questions and ground truth datasets and checker used for recall@k score measuring.

### AI usage

AI was used to generate several iterations of the chunking algorithm code, which was revised by the author, who added comments and additional context. AI was also used for debugging, refactoring and docstrings. It was also used to check the compliance with the subject.
