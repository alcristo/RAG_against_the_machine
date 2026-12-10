from fastapi import FastAPI, Request, Query
from contextlib import asynccontextmanager
from pydantic import BaseModel
from src.cli.commands import search, answer
from src.answer import load_model
from src.models import MinimalSearchResults, MinimalAnswer
from typing import Dict, Any, AsyncGenerator


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[Any, Any]:
    print("Loading model...")
    model, tokenizer = load_model()
    app.state.model = model
    app.state.tokenizer = tokenizer
    print("Model loaded.")
    yield
    print("Shutting down API...")
    del app.state.model
    del app.state.tokenizer
    print("Model released.")


app = FastAPI(
    title="RAG Against the Machine",
    description="An API for querying a Retrieval-Augmented Generation System",
    version="0.1.0",
    lifespan=lifespan
)


class SearchRequest(BaseModel):
    query: str = Query(min_length=1)
    k: int = Query(default=5, ge=1, le=50)


class AnswerRequest(BaseModel):
    query: str = Query(min_length=1)
    k: int = Query(default=5, ge=1, le=50)


@app.get("/")
def root() -> Dict[str, Any]:
    return {"message": "RAG API is running"}


@app.post("/search", response_model=MinimalSearchResults)
def search_endpoint(
    query: str = Query(min_length=1),
    k: int = Query(default=5, ge=1, le=50)
) -> MinimalSearchResults:
    return search(query, k)


@app.post("/ask", response_model=MinimalAnswer)
def ask_endpoint(
    request: Request,
    query: str = Query(min_length=1),
    k: int = Query(default=5, ge=1, le=50)
) -> MinimalAnswer:
    return answer(
        query,
        k,
        request.app.state.model,
        request.app.state.tokenizer
    )
