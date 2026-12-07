from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.cli.commands import search, answer
from src.models import MinimalSearchResults, MinimalAnswer


app = FastAPI(
    title="RAG Against the Machine",
    description="An API for querying a Retrieval-Augmented Generation System",
    version="0.1.0"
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
def ask_endpoint(request: AnswerRequest) -> MinimalAnswer:
    return answer(request.query, request.k)
