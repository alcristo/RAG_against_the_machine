*This project has been created as part of the 42 curriculum by [alcristo](https://github.com/alcristo)*

# RAG against the machine

Retrival-Augmented Generation in vLLM

## Description

In this project, a small LLM has to answer a set of questions. One can train an AI to do that, but once the information it knows has changed, the model is obsolete, and it will need to be trained again. Such process is expensive, so it would be inefficient to keep an AI updated. However, there is a better way to do that: the AI gets access to an information source, takes the sources and answers.

The method described above is called *Retrieval Augmented Generation*, and it's used to enhance the answers made by an LLM. This project will make a full RAG pipeline, from preparing the sources to generating an answer from such sources.

### System Architecture

Retrieval-Augmented Generation consists of several steps:

- Chunking: a file database, called `corpus`, is divided into chunks. Such chunks should have semantic sense; in other words, the content in the chunk has to be coherent.
- Indexing (+ embedding): when all files have been divided, a lexical index is generated. Such index contains a word and all the times appearing in each chunk. Semantic embeddings for each chunk may be generated too, in order to search with natural language.
- Retrieval: when a question is asked, lexical and semantic algorithms search the $k$ chunks that should contain the answer.
- Generation: a LLM uses the previously retrieved chunks to generate an answer to the question.

### Chunking strategy

A LLM can't just open a file, read it and try to guess whether the answer is in the file or not. It must get the most relevant lines regarding the answer from a set of many files that contain many more lines.

In order to get these relevant lines, the files must be divided in chunks. Such chunks must not have more than a certain size. This project forbids the generation of chunks larger than 2000 characters.

The chunking strategy depends on the file format. This project implemented chunking strategies for Python code (`.py` files) and Markdown (`.md` files). Additionally, `.txt` files were chunked using the Markdown strategy.

- Chunks from Python code files are built using the AST default library. The code is divided in units composed of classes, functions and any other instance are recursively created.
- Chunks from Markdown files are built using the `markdown-it-py` library. The file is then divided in units representing individual Markdown blocks (paragraphs, code or HTML fences, tables, ordered/bullet lists or quote blocks).
- For each file, the chunks are assembled from their respective units until the maximum character size is about to be reached. Oversized units are divided into smaller units according to the last newline from the unit start if it is inside the given maximum chunk size. Chunks that are not the first one in the file have an overlap of one unit.

After chunking, the lexical index is built and the semantic embeddings are generated:

- In order to build the lexical index, the RegEx (`re`) and Natural Language Toolkit (`nltk`) packages were used. According to the index, a word is a sequence of characters, numbers and underscores. All words are saved in lowercase and lemmatized using `nltk.stem.WordNetLemmatizer`, and snake_case words are saved and then separated into their words, which are saved too.
- Semantic embeddings are generated with a static embedder due to the amount of time a normal LLM takes to embed the contents of a chunk.
- For both index and embeddings, the file name and some context (classes, functions, headings, ...) were added to the contents (only for indexing purposes, not inside the actual chunk contents) in order to improve successful retrieval.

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

If the max_chunk_size is different to the one used for indexing, the index and embeddings are rebuilt from scratch.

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

A fairly good retrieval algorithm is the $\text{TF-IDF} = TF · IDF$. This method favors terms that appear in few documents, but that are repeated within a document. So, tf-idt tends to filter out common terms.

The Okapi BM25 algorithm is one of the most used search engine algorithms. The BM25 score of a document $D$ matching a query $Q$ is:

$$
score(D, Q) = \sum_{q \epsilon Q} IDF(q) \frac{TF(q,D)(k_1 + 1)}{TF(q,D) + k_1 (1 - b + b \frac{|D|}{avgdl})}
$$

- $|D|$: D length in words.
- $avgdl$: Average document length (in terms) in the text collection.
- $k_1$: a free parameter that favors term repetition. Usually $k_1 = \left[ 1.2, 2.0\right]$.
- $b$ a free parameter that punishes long documents. Usually $b = 0.75$.

Unlike tf-idf, BM25 gives a fair weight to all documents via document length normalization, giving more relevant search results.

#### Semantic embeddings

The semantic embeddings of a text are, essentailly, a multi-dimensional vector, with each dimension representing a context. In geometry, the cosine component of the dot product acknowledges whether two vectors point in the same or in the opposite direction ($\cos \theta = \pm 1$), or are pointing in orthogonal directions ($\cos \theta = 0$). So, the dot product of the semantic embeddings of two strings would acknowledge whether both strings are related or not.

This way, the absolute value of the dot product of the chunk embeddings and the query embeddings tells us if the chunk contains the information the question is asking or not.

#### Reciprocal Rank Fusion

Due to the implementation of both lexical and semantic search methods were used to score chunks, reciprocal rank fusion (RRF) was implemented. RRF takes the lexical and semantic ranks of a chunk $i$ and combines them in a fused rank according to a weight $w$:

$$
RRF(i) = \frac{w}{k + r^{lex}_i} + \frac{1 - w}{k + r^{sem}_i}
$$

- $k$ acknowledges how much the top places are worth. Normally, $k = 60$.
- $r^{lex}_i$ and $r^{sem}_i$ are the lexical and semantic ranks of chunk $i$.

The LLM used for this project is Qwen3-0.6B, and it has been tuned to answer only with the information in the chunks.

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

Chunk splitting methods:

| Configuration | Recall@5 (Markdown) |
| - | - |
| Original implementation | 83% |
| Improved hyphen regex | 86% |
| Lemmatization | 87% |
| CamelCase splitting | 85% |

Chunk size benchmark:

| Chunk size | Number of chunks | Recall@5 (Python) | Recall@5 (Markdown) |
| - | - | - | - |
| 500  | 57084 | 80.8% | 81% |
| 700  | 45080 | 80.8% | 82% |
| 1000 | 36626 | 78.8% | 82% |
| 1200 | 33508 | 79.8% | 84% |
| 1500 | 30716 | 80.8% | 84% |
| 1700 | 29448 | 77.8% | 85% |
| 2000 | 28140 | 81.8% | 87% |

### Challenges faced

Testing answers for the whole dataset took much time (about an hour) in the usual computers, so I decided to create a script that picks 5 random questions, so then I could call `search_dataset` to retrieve the sources and answer them with `answer_dataset`.

## Instructions

To install the dependencies, run:

```bash
make install
```

To index the corpus, run:

```bash
uv run python3 -m src index -max_chunk_size [int]
```

To search sources for a question, run:

```bash
uv run python3 -m src search -query [question] -k [int]
```

To search sources for a dataset f questions, run:

```bash
uv run python3 -m src search_dataset -dataset_path [path] -k [int] -save_directory [path]
```

To make a LLM answer a question, run:

```bash
uv run python3 -m src answer -query [question] -k [int]
```

To make a LLM answer a set of questions using the sources obtained in `search_dataset`, run:

```bash
uv run python3 -m src answer_dataset -student_search_results_path [path] -save_directory [path]
```

To evaluate the recall@k scores of a set of sources, run:

```bash
uv run python3 -m src evaluate -student_search_results_path [path] -dataset_path [path]
```

### API

This project implements a HTTP API with two endpoints for searching sources for a question and answering it. To use it, run one of these commands:

```bash
uv run python -m api.__main__:app
make api
```

Then, search in your browser:

```
http://127.0.0.1:8000/docs
```

### Example usage

## Resources

### AI usage

AI was used to generate several iterations of the chunking algorithm code, which was revised by the author, who added comments and additional context. AI was also used for debugging and refactoring.