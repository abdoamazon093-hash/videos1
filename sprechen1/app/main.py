import logging
import mimetypes
import os
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request, Response
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from starlette.middleware.gzip import DEFAULT_EXCLUDED_CONTENT_TYPES
import httpx

from app.config import BASE_DIR, HOST, PORT, COACH_URL
from app.db import init_db
from app.services.seeder import seed_werkstatt_b2
from app.routers import upload, documents, vocab, export, backup, memorizer, audio_trimmer, b2_extractor, reader, tts_export

mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("vocab_tutor")


_coach_http_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _coach_http_client
    # Startup
    logger.info("Starting up Vocab Tutor application...")
    init_db()
    seeded = seed_werkstatt_b2()
    _coach_http_client = httpx.AsyncClient(
        timeout=30.0,
        limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
    )
    logger.info(f"Database ready with {seeded} initial seed words.")
    yield
    # Shutdown
    if _coach_http_client is not None:
        await _coach_http_client.aclose()
        _coach_http_client = None
    logger.info("Shutting down Vocab Tutor...")


app = FastAPI(
    title="Vocab Tutor B2/C1 - Interactive Dictionary Platform",
    description="Intelligent vocabulary extraction, audio pronunciation, Perfekt conjugations, and standalone export.",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    GZipMiddleware,
    minimum_size=500,
    exclude_content_types=DEFAULT_EXCLUDED_CONTENT_TYPES + ("application/pdf",),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API Routers
app.include_router(upload.router)
app.include_router(documents.router)
app.include_router(vocab.router)
app.include_router(export.router)
app.include_router(backup.router)
app.include_router(memorizer.router)
app.include_router(audio_trimmer.router)
app.include_router(b2_extractor.router)
app.include_router(reader.router)
app.include_router(tts_export.router)

# Static files
STATIC_DIR = BASE_DIR / "app" / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
PORTAL_STATIC_DIR = BASE_DIR.parent / "static"
_THEME_NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}


@app.api_route("/portal-theme.css", methods=["GET", "HEAD"], include_in_schema=False)
def serve_portal_theme_css():
    css_file = PORTAL_STATIC_DIR / "portal-theme.css"
    if css_file.exists():
        return FileResponse(str(css_file), media_type="text/css", headers=_THEME_NO_CACHE_HEADERS)
    return Response(content="", media_type="text/css", headers=_THEME_NO_CACHE_HEADERS)


@app.api_route("/portal-theme.js", methods=["GET", "HEAD"], include_in_schema=False)
def serve_portal_theme_js():
    js_file = PORTAL_STATIC_DIR / "portal-theme.js"
    if js_file.exists():
        return FileResponse(str(js_file), media_type="application/javascript", headers=_THEME_NO_CACHE_HEADERS)
    return Response(content="", media_type="application/javascript", headers=_THEME_NO_CACHE_HEADERS)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(
            index_file,
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0"
            }
        )
    return {"message": "Vocab Tutor API is running. UI index.html not yet built."}


@app.get("/sentences")
@app.get("/sentences/")
def serve_sentences_page():
    sentences_file = STATIC_DIR / "sentences.html"
    if sentences_file.exists():
        return FileResponse(
            sentences_file,
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0"
            }
        )
    return {"message": "Sentence Memorizer UI not yet built."}


@app.get("/audio-trimmer")
@app.get("/audio-trimmer/")
def serve_audio_trimmer_page():
    trimmer_file = STATIC_DIR / "audio_trimmer.html"
    if trimmer_file.exists():
        return FileResponse(
            trimmer_file,
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0"
            }
        )
    return {"message": "Goethe Audio Silence Trimmer UI not yet built."}


@app.get("/reader")
@app.get("/reader/")
def serve_reader_page():
    reader_file = STATIC_DIR / "reader.html"
    if reader_file.exists():
        return FileResponse(
            reader_file,
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0"
            }
        )
    return {"message": "Interactive Document Reader UI not yet built."}


async def forward_to_coach(request: Request, url: str):
    global _coach_http_client
    try:
        body = await request.body()
        headers = dict(request.headers)
        headers.pop("host", None)
        headers.pop("content-length", None)
        headers.pop("accept-encoding", None)

        if _coach_http_client is None or _coach_http_client.is_closed:
            _coach_http_client = httpx.AsyncClient(
                timeout=30.0,
                limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
            )
        resp = await _coach_http_client.request(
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
        logger.error(f"Error forwarding to German Coach ({url}): {e}")
        return JSONResponse(
            {"error": "German Coach service unreachable", "details": str(e)},
            status_code=502,
        )


def _resolve_coach_url() -> str:
    env_url = os.getenv("COACH_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    rt_override = os.getenv("VIDEOS1_RUNTIME_PORTS_FILE", "").strip()
    rt_file = Path(rt_override) if rt_override else (BASE_DIR.parent / ".runtime_ports.json")
    if rt_file.is_file():
        try:
            import json as _json
            data = _json.loads(rt_file.read_text(encoding="utf-8"))
            svc = (data.get("services") or {}).get("german_coach")
            if isinstance(svc, dict) and svc.get("url"):
                return str(svc["url"]).rstrip("/")
        except Exception:
            pass
    return COACH_URL.rstrip("/")


@app.api_route("/api/clips{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_clips(path: str, request: Request):
    url = f"{_resolve_coach_url()}/api/clips{path}"
    if request.url.query:
        url += f"?{request.url.query}"
    resp = await forward_to_coach(request, url)
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


@app.api_route("/api/ask{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_ask(path: str, request: Request):
    url = f"{_resolve_coach_url()}/api/ask{path}"
    if request.url.query:
        url += f"?{request.url.query}"
    return await forward_to_coach(request, url)


@app.get("/api/version")
def get_version():
    vf = BASE_DIR / "VERSION"
    if vf.exists():
        val = vf.read_text(encoding="utf-8").strip()
        if val:
            return {"version": val}
    import subprocess
    try:
        tag = subprocess.check_output(["git", "describe", "--tags", "--abbrev=0"], text=True, cwd=str(BASE_DIR)).strip()
    except Exception:
        tag = "v46"
    return {"version": tag}


@app.get("/health")
def health_check():
    return {"status": "ok", "app": "vocab_tutor", "service": "sprechen1_vocab_tutor"}
