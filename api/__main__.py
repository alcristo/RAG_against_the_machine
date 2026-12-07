from fastapi import FastAPI, Request
from contextlib import asynccontextmanager
from pydantic import BaseModel, Field
from src.cli.commands import search, answer
from src.answer import load_model
from src.models import MinimalSearchResults, MinimalAnswer


@asynccontextmanager
async def lifespan(app: FastAPI):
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
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=50)


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=50)


@app.get("/")
def root():
    return {"message": "RAG API is running"}


@app.post("/search", response_model=MinimalSearchResults)
def search_endpoint(request: SearchRequest) -> MinimalSearchResults:
    return search(request.query, request.k)


@app.post("/ask", response_model=MinimalAnswer)
def ask_endpoint(
    request: AnswerRequest, app_request: Request
) -> MinimalAnswer:
    return answer(
        request.query,
        request.k,
        app_request.app.state.model,
        app_request.app.state.tokenizer
    )
