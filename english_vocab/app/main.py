import logging
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request, Response
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import httpx

from app.config import BASE_DIR, HOST, PORT, COACH_URL
from app.db import init_db
from app.services.seeder import seed_english_starter
from app.routers import upload, documents, vocab, export, backup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("english_vocab_tutor")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up English Vocab Tutor application...")
    init_db()
    seeded = seed_english_starter()
    logger.info(f"English DB ready with {seeded} initial seed words.")
    yield
    logger.info("Shutting down English Vocab Tutor...")


app = FastAPI(
    title="English Vocab Tutor B1-C2 - Interactive Dictionary Platform",
    description="Intelligent English vocabulary extraction, US/UK pronunciation, V1/V2/V3 & Phrasal Verbs, and standalone export.",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


# Include API Routers
app.include_router(upload.router)
app.include_router(documents.router)
app.include_router(vocab.router)
app.include_router(export.router)
app.include_router(backup.router)

# Static files
STATIC_DIR = BASE_DIR / "app" / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(
            index_file,
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0"
            }
        )
    return {"message": "English Vocab Tutor API is running. UI index.html not found."}


async def forward_to_coach(request: Request, url: str):
    try:
        body = await request.body()
        headers = dict(request.headers)
        headers.pop("host", None)
        headers.pop("content-length", None)

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.request(
                method=request.method,
                url=url,
                headers=headers,
                content=body,
            )
            response_headers = dict(resp.headers)
            response_headers.pop("content-length", None)
            response_headers.pop("content-encoding", None)
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                headers=response_headers,
                media_type=resp.headers.get("content-type"),
            )
    except Exception as e:
        logger.error(f"Error forwarding to English Coach ({url}): {e}")
        return JSONResponse(
            {"error": "English Coach service unreachable", "details": str(e)},
            status_code=502,
        )


@app.api_route("/api/clips{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_clips(path: str, request: Request):
    url = f"{COACH_URL}/api/clips{path}"
    if request.url.query:
        url += f"?{request.url.query}"
    return await forward_to_coach(request, url)


@app.api_route("/api/ask{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_ask(path: str, request: Request):
    url = f"{COACH_URL}/api/ask{path}"
    if request.url.query:
        url += f"?{request.url.query}"
    return await forward_to_coach(request, url)


def _read_version_tag() -> str:
    for vf in (BASE_DIR / "VERSION", BASE_DIR.parent / "VERSION"):
        if vf.exists():
            val = vf.read_text(encoding="utf-8").strip()
            if val:
                return val
    import subprocess
    try:
        return subprocess.check_output(
            ["git", "describe", "--tags", "--abbrev=0"],
            text=True,
            cwd=str(BASE_DIR.parent),
        ).strip()
    except Exception:
        return "v1"


@app.get("/api/version")
def get_version():
    return {"version": _read_version_tag()}


@app.get("/health")
def health_check():
    return {"status": "ok", "app": "english_vocab_tutor", "service": "english_vocab_tutor"}
