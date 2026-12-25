"""HTTP API and chat page for asking questions about the documents."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from grounded_rag import generate
from grounded_rag.store import VectorStore

DOCS_DIR = Path("data/docs")
INDEX_DIR = Path("data/index")
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Grounded RAG", version="0.1.0")

# Serve the source PDFs so citations can link straight to the cited page
if DOCS_DIR.is_dir():
    app.mount("/files", StaticFiles(directory=DOCS_DIR), name="files")

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; "
        "connect-src 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}


@lru_cache
def get_store() -> VectorStore:
    """Load the index once, on first use."""
    if not (INDEX_DIR / "vectors.npy").exists():
        raise HTTPException(
            status_code=503,
            detail="Search index not found. Run: uv run grounded-rag index",
        )
    return VectorStore.load(INDEX_DIR)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class CitationOut(BaseModel):
    number: int
    source: str
    page: int


class PassageOut(BaseModel):
    number: int
    source: str
    page: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[CitationOut]
    passages: list[PassageOut]
    latency_ms: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


# A plain "def" endpoint runs in a worker thread, so a slow model call
# does not block other requests.
@app.post("/api/ask")
def ask(
    req: AskRequest, store: Annotated[VectorStore, Depends(get_store)]
) -> AskResponse:
    result = generate.answer(req.question.strip(), store)
    return AskResponse(
        answer=result.text,
        refused=result.is_refusal,
        citations=[CitationOut(**vars(c)) for c in result.citations],
        passages=[
            PassageOut(
                number=n,
                source=chunk.source,
                page=chunk.page,
                score=round(score, 3),
                text=chunk.text,
            )
            for n, (chunk, score) in enumerate(result.retrieved, start=1)
        ],
        latency_ms=round(result.latency_ms),
    )


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def chat_page() -> HTMLResponse:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html, headers=SECURITY_HEADERS)


@app.get("/app.js", include_in_schema=False)
def chat_script() -> Response:
    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    return Response(script, media_type="text/javascript", headers=SECURITY_HEADERS)
