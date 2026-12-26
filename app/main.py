import os
import sys
import subprocess
import logging
import mimetypes
import asyncio
from pathlib import Path
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request, Response, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from starlette.middleware.gzip import DEFAULT_EXCLUDED_CONTENT_TYPES
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")

from app.config import settings
from app.runtime_ports import (
    CORE_SERVICE_ORDER,
    SERVICE_SPECS,
    allocate_service_ports,
    get_runtime_ports_file,
    load_runtime_state,
    resolve_initial_service_url,
    save_runtime_state,
)

logger = logging.getLogger("unified_platform")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
SPRECHEN_DIR = BASE_DIR / "sprechen1"
COACH_DIR = BASE_DIR / "german_coach"
EN_VOCAB_DIR = BASE_DIR / "english_vocab"
EN_COACH_DIR = BASE_DIR / "english_coach"

VOCAB_URL = resolve_initial_service_url("sprechen1", "VOCAB_TUTOR_URL", 8096)
COACH_URL = resolve_initial_service_url("german_coach", "GERMAN_COACH_URL", 8085)
EN_VOCAB_URL = resolve_initial_service_url("english_vocab", "EN_VOCAB_URL", 8086)
EN_COACH_URL = resolve_initial_service_url("english_coach", "EN_COACH_URL", 8001)

http_client: Optional[httpx.AsyncClient] = None
_ORIG_HTTPX_ASYNC_CLIENT = httpx.AsyncClient
child_processes: List[asyncio.subprocess.Process] = []


async def check_service(url: str, path: str = "/health", expected_service: Optional[str] = None) -> bool:
    try:
        async with httpx.AsyncClient(timeout=0.45) as client:
            res = await client.get(f"{url}{path}")
            if res.status_code != 200:
                return False
            if expected_service:
                data = res.json()
                return isinstance(data, dict) and data.get("service") == expected_service
            return True
    except Exception:
        return False


def _child_service_env(work_dir: Path, extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = os.environ.copy()
    for stale_key in ("DB_PATH", "HOST", "PORT", "VIDEOS1_EXTERNAL_SERVICES"):
        env.pop(stale_key, None)
    env_file = (work_dir / ".env").resolve()
    if env_file.is_file():
        env["APP_ENV_FILE"] = str(env_file)
    env["VIDEOS1_RUNTIME_PORTS_FILE"] = str(get_runtime_ports_file(BASE_DIR))
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items() if v is not None})
    return env


def _hidden_subprocess_kwargs() -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "stdin": asyncio.subprocess.DEVNULL,
        "stdout": asyncio.subprocess.DEVNULL,
        "stderr": asyncio.subprocess.DEVNULL,
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
        si = subprocess.STARTUPINFO()
        si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 0)
        si.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
        kwargs["startupinfo"] = si
    return kwargs


async def ensure_service_running(
    name: str,
    port: int,
    work_dir: Path,
    check_path: str = "/",
    expected_service: Optional[str] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> Optional[int]:
    if not work_dir.exists():
        return None
    url = f"http://127.0.0.1:{port}"
    if await check_service(url, check_path, expected_service=expected_service):
        logger.info(f"Service {name} is already running on {url}")
        return None

    logger.info(f"Service {name} not detected on port {port}. Spawning internal worker...")
    venv_py = BASE_DIR / ".venv" / "Scripts" / "python.exe"
    py_bin = str(venv_py if venv_py.is_file() else Path(sys.executable))
    resolved_dir = work_dir.resolve()
    child_env = _child_service_env(
        resolved_dir,
        extra_env={"HOST": "127.0.0.1", "PORT": str(port), **(extra_env or {})},
    )
    proc = await asyncio.create_subprocess_exec(
        py_bin, "-m", "uvicorn", "app.main:app", "--app-dir", str(resolved_dir), "--host", "127.0.0.1", "--port", str(port),
        cwd=str(resolved_dir),
        env=child_env,
        **_hidden_subprocess_kwargs(),
    )
    child_processes.append(proc)

    for _ in range(30):
        await asyncio.sleep(0.25)
        if await check_service(url, check_path, expected_service=expected_service):
            logger.info(f"Service {name} successfully started and ready on {url}")
            return proc.pid
    logger.warning(f"Service {name} process started (PID {proc.pid}) but did not respond to health check in time.")
    return proc.pid


def _current_portal_port() -> int:
    try:
        return int(os.getenv("PORT", str(settings.port)))
    except Exception:
        return int(settings.port)


def _port_from_url(url: str) -> Optional[int]:
    try:
        from urllib.parse import urlparse
        parsed = urlparse(url)
        return int(parsed.port) if parsed.port else None
    except Exception:
        return None


def _active_reserved_ports() -> set[int]:
    reserved = {_current_portal_port()}
    for u in (VOCAB_URL, COACH_URL, EN_VOCAB_URL, EN_COACH_URL):
        p = _port_from_url(u)
        if p:
            reserved.add(p)
    return reserved


async def _ensure_english_service_dynamic(service_key: str) -> str:
    global EN_VOCAB_URL, EN_COACH_URL
    reserved = _active_reserved_ports()
    current_port = _port_from_url(EN_VOCAB_URL if service_key == "english_vocab" else EN_COACH_URL)
    if current_port in reserved:
        reserved.discard(current_port)
    state = load_runtime_state(get_runtime_ports_file(BASE_DIR))
    alloc = allocate_service_ports(
        (service_key,),
        reserved_ports=reserved,
        runtime_state=state,
    )[service_key]
    port = int(alloc["port"])
    url = str(alloc["url"])
    work_dir = EN_VOCAB_DIR if service_key == "english_vocab" else EN_COACH_DIR
    extra_env = {"COACH_URL": EN_COACH_URL} if service_key == "english_vocab" else {"VOCAB_URL": EN_VOCAB_URL}
    pid = await ensure_service_running(
        service_key,
        port,
        work_dir,
        alloc["health_path"],
        expected_service=alloc["service_id"],
        extra_env=extra_env,
    )
    if service_key == "english_vocab":
        EN_VOCAB_URL = url
    else:
        EN_COACH_URL = url
    if pid:
        services_map = dict(state.get("services") or {})
        services_map[service_key] = {
            "service_id": alloc["service_id"],
            "host": "127.0.0.1",
            "port": port,
            "url": url,
            "health_path": alloc["health_path"],
            "pid": pid,
            "cwd": str(work_dir.resolve()),
            "cmd_marker": "uvicorn app.main:app",
        }
        save_runtime_state({**state, "base_dir": str(BASE_DIR.resolve()), "services": services_map}, get_runtime_ports_file(BASE_DIR))
    return url


@asynccontextmanager
async def lifespan(app: FastAPI):
    global http_client, VOCAB_URL, COACH_URL, EN_VOCAB_URL, EN_COACH_URL
    http_client = httpx.AsyncClient(timeout=90.0, limits=httpx.Limits(max_keepalive_connections=50, max_connections=100))

    if os.getenv("VIDEOS1_EXTERNAL_SERVICES") != "1":
        rt_file = get_runtime_ports_file(BASE_DIR)
        state = load_runtime_state(rt_file)
        allocs = allocate_service_ports(
            ("german_coach", "sprechen1", "english_vocab", "english_coach"),
            reserved_ports={_current_portal_port()},
            runtime_state=state,
        )
        COACH_URL = str(allocs["german_coach"]["url"])
        VOCAB_URL = str(allocs["sprechen1"]["url"])
        EN_VOCAB_URL = str(allocs["english_vocab"]["url"])
        EN_COACH_URL = str(allocs["english_coach"]["url"])

        pids = await asyncio.gather(
            ensure_service_running(
                "sprechen1_vocab_tutor",
                allocs["sprechen1"]["port"],
                SPRECHEN_DIR,
                allocs["sprechen1"]["health_path"],
                expected_service=allocs["sprechen1"]["service_id"],
                extra_env={"COACH_URL": COACH_URL},
            ),
            ensure_service_running(
                "german_coach",
                allocs["german_coach"]["port"],
                COACH_DIR,
                allocs["german_coach"]["health_path"],
                expected_service=allocs["german_coach"]["service_id"],
                extra_env={"VOCAB_URL": VOCAB_URL, "VOCAB_TUTOR_URL": VOCAB_URL},
            ),
            ensure_service_running(
                "english_vocab",
                allocs["english_vocab"]["port"],
                EN_VOCAB_DIR,
                allocs["english_vocab"]["health_path"],
                expected_service=allocs["english_vocab"]["service_id"],
                extra_env={"COACH_URL": EN_COACH_URL},
            ),
            ensure_service_running(
                "english_coach",
                allocs["english_coach"]["port"],
                EN_COACH_DIR,
                allocs["english_coach"]["health_path"],
                expected_service=allocs["english_coach"]["service_id"],
                extra_env={"VOCAB_URL": EN_VOCAB_URL},
            ),
        )
        dir_map = {
            "sprechen1": SPRECHEN_DIR,
            "german_coach": COACH_DIR,
            "english_vocab": EN_VOCAB_DIR,
            "english_coach": EN_COACH_DIR,
        }
        pid_map = dict(zip(("sprechen1", "german_coach", "english_vocab", "english_coach"), pids))
        services_map = dict(state.get("services") or {})
        for svc_key, pid_val in pid_map.items():
            a = allocs[svc_key]
            existing_pid = (services_map.get(svc_key) or {}).get("pid") if isinstance(services_map.get(svc_key), dict) else None
            services_map[svc_key] = {
                "service_id": a["service_id"],
                "host": "127.0.0.1",
                "port": a["port"],
                "url": a["url"],
                "health_path": a["health_path"],
                "pid": pid_val or existing_pid,
                "cwd": str(dir_map[svc_key].resolve()),
                "cmd_marker": "uvicorn app.main:app",
            }
        save_runtime_state(
            {**state, "base_dir": str(BASE_DIR.resolve()), "services": services_map},
            rt_file,
        )

    yield

    if http_client:
        await http_client.aclose()
    for proc in child_processes:
        try:
            proc.terminate()
            await proc.wait()
        except Exception:
            pass


app = FastAPI(
    title="Dual-Language Unified Platform | المنصة الشاملة للألماني والإنجليزي",
    description="Unified platform integrating German (Vocab Tutor + German Coach) and English (English Vocab + English Coach) with isolated SQLite DBs.",
    version="3.0.0",
    lifespan=lifespan,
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


@app.middleware("http")
async def enforce_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if (
        (request.url.path.startswith("/api/tts") and not request.url.path.startswith("/api/tts/export-mp3"))
        or request.url.path.startswith("/en/api/tts")
    ):
        if "cache-control" not in response.headers:
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response
    if request.url.path.startswith("/api/correct/fast-stream"):
        response.headers["Cache-Control"] = "no-cache, no-transform"
        response.headers["X-Accel-Buffering"] = "no"
        return response
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


async def forward_request(
    target_base: str,
    request: Request,
    custom_path: Optional[str] = None,
    timeout_sec: Optional[float] = None,
) -> Response:
    global http_client
    try:
        loop = asyncio.get_running_loop()
        if not http_client or http_client.is_closed or getattr(http_client, "_loop", None) is not loop:
            http_client = httpx.AsyncClient(timeout=90.0)
            http_client._loop = loop
    except Exception:
        if not http_client or http_client.is_closed:
            http_client = httpx.AsyncClient(timeout=90.0)

    path = custom_path if custom_path is not None else request.url.path
    url = f"{target_base}{path}"
    if request.url.query:
        url += f"?{request.url.query}"

    headers = dict(request.headers)
    headers.pop("host", None)
    headers.pop("content-length", None)
    headers.pop("accept-encoding", None)

    try:
        body = await request.body()
        req_kwargs: Dict[str, Any] = {
            "method": request.method,
            "url": url,
            "headers": headers,
            "content": body,
        }
        if timeout_sec is not None:
            req_kwargs["timeout"] = timeout_sec
        try:
            resp = await http_client.request(**req_kwargs)
        except httpx.ConnectError:
            if target_base == EN_VOCAB_URL:
                new_base = await _ensure_english_service_dynamic("english_vocab")
                req_kwargs["url"] = f"{new_base}{path}" + (f"?{request.url.query}" if request.url.query else "")
                resp = await http_client.request(**req_kwargs)
            elif target_base == EN_COACH_URL:
                new_base = await _ensure_english_service_dynamic("english_coach")
                req_kwargs["url"] = f"{new_base}{path}" + (f"?{request.url.query}" if request.url.query else "")
                resp = await http_client.request(**req_kwargs)
            else:
                raise

        response_headers = dict(resp.headers)
        response_headers.pop("content-length", None)
        response_headers.pop("content-encoding", None)
        if path.startswith("/api/audio-trimmer") or path.startswith("/api/tts/export-mp3"):
            response_headers["cache-control"] = "no-store, no-cache, must-revalidate, max-age=0"

        return Response(
            content=resp.content,
            status_code=resp.status_code,
            headers=response_headers,
            media_type=resp.headers.get("content-type"),
        )
    except Exception as e:
        logger.error(f"Error proxying {request.method} {url}: {e}")
        return JSONResponse(
            {"error": "Upstream service unreachable", "details": str(e), "target": target_base},
            status_code=status.HTTP_502_BAD_GATEWAY
        )


async def forward_streaming_request(
    target_base: str,
    request: Request,
    custom_path: Optional[str] = None,
    timeout_sec: float = 300.0,
) -> Response:
    """Streams large uploads & HTTP Range (206) downloads without buffering whole files in RAM."""
    global http_client
    path = custom_path if custom_path is not None else request.url.path
    url = f"{target_base}{path}"
    if request.url.query:
        url += f"?{request.url.query}"

    headers = dict(request.headers)
    headers.pop("host", None)
    headers["accept-encoding"] = "identity"
    headers.pop("connection", None)

    has_body = request.method.upper() in ("POST", "PUT", "PATCH")
    req_content = request.stream() if has_body else None

    use_pooled = httpx.AsyncClient is _ORIG_HTTPX_ASYNC_CLIENT
    owns_client = not use_pooled
    if use_pooled:
        try:
            loop = asyncio.get_running_loop()
            if not http_client or http_client.is_closed or getattr(http_client, "_loop", None) is not loop:
                http_client = httpx.AsyncClient(
                    timeout=90.0,
                    limits=httpx.Limits(max_keepalive_connections=50, max_connections=100),
                )
                http_client._loop = loop
        except Exception:
            if not http_client or http_client.is_closed:
                http_client = httpx.AsyncClient(
                    timeout=90.0,
                    limits=httpx.Limits(max_keepalive_connections=50, max_connections=100),
                )
        client = http_client
    else:
        client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_sec, connect=10.0))

    stream_cm = client.stream(
        method=request.method,
        url=url,
        headers=headers,
        content=req_content,
        timeout=httpx.Timeout(timeout_sec, connect=10.0),
    )
    try:
        resp = await stream_cm.__aenter__()
    except Exception as e:
        if owns_client:
            await client.aclose()
        logger.error(f"Error streaming proxy {request.method} {url}: {e}")
        return JSONResponse(
            {"error": "Upstream service unreachable", "details": str(e), "target": target_base},
            status_code=status.HTTP_502_BAD_GATEWAY,
        )

    response_headers = dict(resp.headers)
    had_content_encoding = "content-encoding" in response_headers
    response_headers.pop("transfer-encoding", None)
    response_headers.pop("content-encoding", None)
    response_headers.pop("connection", None)
    response_headers.pop("keep-alive", None)
    if had_content_encoding:
        response_headers.pop("content-length", None)
    if path.startswith("/api/tts/export-mp3"):
        response_headers["cache-control"] = "no-store, no-cache, must-revalidate, max-age=0"

    if request.method.upper() == "HEAD":
        try:
            await stream_cm.__aexit__(None, None, None)
        finally:
            if owns_client:
                await client.aclose()
        return Response(
            content=b"",
            status_code=resp.status_code,
            headers=response_headers,
            media_type=resp.headers.get("content-type"),
        )

    async def iter_upstream():
        try:
            async for chunk in resp.aiter_bytes(chunk_size=65536):
                if chunk:
                    yield chunk
        finally:
            await stream_cm.__aexit__(None, None, None)
            if owns_client:
                await client.aclose()

    return StreamingResponse(
        iter_upstream(),
        status_code=resp.status_code,
        headers=response_headers,
        media_type=resp.headers.get("content-type"),
    )


def _no_cache_file(
    file_path: Path,
    media_type: Optional[str] = None,
    not_found_msg: str = "Not found",
    extra_headers: Optional[Dict[str, str]] = None,
):
    if file_path.exists():
        headers = {
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        }
        if extra_headers:
            headers.update(extra_headers)
        kwargs: Dict[str, Any] = {"headers": headers}
        if media_type:
            kwargs["media_type"] = media_type
        return FileResponse(file_path, **kwargs)
    raise HTTPException(status_code=404, detail=not_found_msg)


# ============================================================================
# Front-end Direct Views & Static Assets (German & English)
# ============================================================================

@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<text y=".9em" font-size="90">🇩🇪</text></svg>'
    )
    return Response(
        content=svg,
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=604800"},
    )


@app.api_route("/manifest.webmanifest", methods=["GET", "HEAD"], include_in_schema=False)
def serve_manifest():
    return _no_cache_file(
        STATIC_DIR / "manifest.webmanifest",
        media_type="application/manifest+json",
        not_found_msg="manifest.webmanifest not found.",
    )


@app.api_route("/sw.js", methods=["GET", "HEAD"], include_in_schema=False)
def serve_service_worker():
    return _no_cache_file(
        STATIC_DIR / "sw.js",
        media_type="application/javascript; charset=utf-8",
        not_found_msg="sw.js not found.",
        extra_headers={"Service-Worker-Allowed": "/"},
    )


@app.api_route("/vocab", methods=["GET", "HEAD"], response_class=FileResponse)
@app.api_route("/vocab/", methods=["GET", "HEAD"], response_class=FileResponse)
def serve_vocab():
    return _no_cache_file(SPRECHEN_DIR / "app" / "static" / "index.html", not_found_msg="Vocab Tutor index.html not found.")


@app.api_route("/sentences", methods=["GET", "HEAD"], response_class=FileResponse)
@app.api_route("/sentences/", methods=["GET", "HEAD"], response_class=FileResponse)
def serve_sentences():
    return _no_cache_file(SPRECHEN_DIR / "app" / "static" / "sentences.html", not_found_msg="Sentence Memorizer sentences.html not found.")


@app.api_route("/audio-trimmer", methods=["GET", "HEAD"], response_class=FileResponse)
@app.api_route("/audio-trimmer/", methods=["GET", "HEAD"], response_class=FileResponse)
def serve_audio_trimmer():
    return _no_cache_file(SPRECHEN_DIR / "app" / "static" / "audio_trimmer.html", not_found_msg="Goethe Audio Silence Trimmer audio_trimmer.html not found.")


@app.api_route("/reader", methods=["GET", "HEAD"], response_class=FileResponse)
@app.api_route("/reader/", methods=["GET", "HEAD"], response_class=FileResponse)
def serve_reader():
    return _no_cache_file(SPRECHEN_DIR / "app" / "static" / "reader.html", not_found_msg="Document Reader reader.html not found.")


@app.api_route("/coach", methods=["GET", "HEAD"], response_class=FileResponse)
@app.api_route("/coach/", methods=["GET", "HEAD"], response_class=FileResponse)
def serve_coach():
    return _no_cache_file(COACH_DIR / "app" / "static" / "index.html", not_found_msg="German Coach index.html not found.")


@app.api_route("/static/styles.css", methods=["GET", "HEAD"])
def serve_coach_css():
    return _no_cache_file(COACH_DIR / "app" / "static" / "styles.css", media_type="text/css")


@app.api_route("/static/app.js", methods=["GET", "HEAD"])
def serve_coach_js():
    return _no_cache_file(COACH_DIR / "app" / "static" / "app.js", media_type="application/javascript")


@app.api_route("/en/vocab", methods=["GET", "HEAD"], response_class=FileResponse)
@app.api_route("/en/vocab/", methods=["GET", "HEAD"], response_class=FileResponse)
def serve_en_vocab():
    return _no_cache_file(EN_VOCAB_DIR / "app" / "static" / "index.html", not_found_msg="English Vocab index.html not found.")


@app.api_route("/en/coach", methods=["GET", "HEAD"], response_class=FileResponse)
@app.api_route("/en/coach/", methods=["GET", "HEAD"], response_class=FileResponse)
def serve_en_coach():
    return _no_cache_file(EN_COACH_DIR / "app" / "static" / "index.html", not_found_msg="English Coach index.html not found.")


@app.api_route("/en/coach/static/styles.css", methods=["GET", "HEAD"])
@app.api_route("/en/static/styles.css", methods=["GET", "HEAD"])
def serve_en_coach_css():
    return _no_cache_file(EN_COACH_DIR / "app" / "static" / "styles.css", media_type="text/css")


@app.api_route("/en/coach/static/app.js", methods=["GET", "HEAD"])
@app.api_route("/en/static/app.js", methods=["GET", "HEAD"])
def serve_en_coach_js():
    return _no_cache_file(EN_COACH_DIR / "app" / "static" / "app.js", media_type="application/javascript")


SPRECHEN_VENDOR_DIR = SPRECHEN_DIR / "app" / "static" / "vendor"
if SPRECHEN_VENDOR_DIR.exists():
    app.mount("/static/vendor", StaticFiles(directory=str(SPRECHEN_VENDOR_DIR)), name="sprechen_vendor")

if STATIC_DIR.exists():
    @app.api_route("/portal-theme.css", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_portal_theme_css():
        return _no_cache_file(
            STATIC_DIR / "portal-theme.css",
            media_type="text/css",
            not_found_msg="portal-theme.css not found.",
        )

    @app.api_route("/portal-theme.js", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_portal_theme_js():
        return _no_cache_file(
            STATIC_DIR / "portal-theme.js",
            media_type="application/javascript",
            not_found_msg="portal-theme.js not found.",
        )

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.api_route("/", methods=["GET", "HEAD"])
def serve_unified_portal():
    hub_file = STATIC_DIR / "index.html"
    if hub_file.exists():
        return _no_cache_file(hub_file)
    return {"message": "Dual-Language Unified Platform is running."}


# ============================================================================
# Dynamic Version Helpers
# ============================================================================

def _read_version_from_dir(project_dir: Path, default: str) -> str:
    vf = project_dir / "VERSION"
    if vf.exists():
        val = vf.read_text(encoding="utf-8").strip()
        if val:
            return val
    try:
        return subprocess.check_output(
            ["git", "describe", "--tags", "--abbrev=0"],
            text=True,
            cwd=str(project_dir),
        ).strip()
    except Exception:
        return default


async def _fetch_upstream_version(url: str, fallback: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=0.35) as client:
            r = await client.get(f"{url}/api/version")
            if r.status_code == 200:
                v = (r.json() or {}).get("version")
                if v:
                    return str(v)
    except Exception:
        pass
    return fallback


@app.get("/api/version")
async def get_version(request: Request):
    portal_ver = _read_version_from_dir(BASE_DIR, "v95")
    de_vocab_ver, en_vocab_ver, en_coach_ver = await asyncio.gather(
        _fetch_upstream_version(VOCAB_URL, _read_version_from_dir(SPRECHEN_DIR, "v48")),
        _fetch_upstream_version(EN_VOCAB_URL, portal_ver),
        _fetch_upstream_version(EN_COACH_URL, portal_ver),
    )
    de_coach_ver = _read_version_from_dir(COACH_DIR, "v57")
    return {
        "platform": "Unified Dual-Language Platform (DE + EN)",
        "vocab_tutor_version": de_vocab_ver,
        "german_coach_version": de_coach_ver,
        "english_vocab_version": en_vocab_ver,
        "english_coach_version": en_coach_ver,
        "current_tag": portal_ver,
    }


# ============================================================================
# German API Routing (Dynamic German Services; preferred :8096 and :8085)
# ============================================================================

def _strip_vocab_prefix(request: Request) -> str:
    p = request.url.path
    return p[6:] if p.startswith("/vocab/") else p


@app.api_route("/api/documents{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_documents(path: str, request: Request):
    return await forward_request(VOCAB_URL, request)


@app.api_route("/vocab/api/documents{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_vocab_prefixed_documents(path: str, request: Request):
    return await forward_request(VOCAB_URL, request, custom_path=_strip_vocab_prefix(request))


@app.api_route("/api/rotation-pool{path:path}", methods=["GET", "POST", "OPTIONS", "HEAD"])
async def proxy_rotation_pool(path: str, request: Request):
    return await forward_request(VOCAB_URL, request)


@app.api_route("/vocab/api/rotation-pool{path:path}", methods=["GET", "POST", "OPTIONS", "HEAD"])
async def proxy_vocab_prefixed_rotation_pool(path: str, request: Request):
    return await forward_request(VOCAB_URL, request, custom_path=_strip_vocab_prefix(request))


@app.api_route("/api/memory-sentences{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
async def proxy_memory_sentences(path: str, request: Request):
    return await forward_request(VOCAB_URL, request)


@app.api_route("/vocab/api/memory-sentences{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
async def proxy_vocab_prefixed_memory_sentences(path: str, request: Request):
    return await forward_request(VOCAB_URL, request, custom_path=_strip_vocab_prefix(request))


@app.api_route("/api/audio-trimmer{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
async def proxy_audio_trimmer(path: str, request: Request):
    return await forward_request(VOCAB_URL, request, timeout_sec=320.0)


@app.api_route("/vocab/api/audio-trimmer{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
async def proxy_vocab_prefixed_audio_trimmer(path: str, request: Request):
    return await forward_request(VOCAB_URL, request, custom_path=_strip_vocab_prefix(request), timeout_sec=320.0)


@app.api_route("/api/b2-extractor{path:path}", methods=["GET", "POST", "OPTIONS", "HEAD"])
async def proxy_b2_extractor(path: str, request: Request):
    return await forward_request(VOCAB_URL, request, timeout_sec=180.0)


@app.api_route("/vocab/api/b2-extractor{path:path}", methods=["GET", "POST", "OPTIONS", "HEAD"])
async def proxy_vocab_prefixed_b2_extractor(path: str, request: Request):
    return await forward_request(VOCAB_URL, request, custom_path=_strip_vocab_prefix(request), timeout_sec=180.0)


@app.api_route("/api/reader{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_reader(path: str, request: Request):
    return await forward_streaming_request(VOCAB_URL, request, timeout_sec=300.0)


@app.api_route("/vocab/api/reader{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_vocab_prefixed_reader(path: str, request: Request):
    return await forward_streaming_request(VOCAB_URL, request, custom_path=_strip_vocab_prefix(request), timeout_sec=300.0)


@app.api_route("/api/words{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_words(path: str, request: Request):
    return await forward_request(VOCAB_URL, request)


@app.api_route("/api/upload{path:path}", methods=["GET", "POST", "OPTIONS"])
async def proxy_upload(path: str, request: Request):
    return await forward_request(VOCAB_URL, request, timeout_sec=300.0)


@app.api_route("/vocab/api/upload{path:path}", methods=["GET", "POST", "OPTIONS"])
async def proxy_vocab_prefix_upload(path: str, request: Request):
    return await forward_request(VOCAB_URL, request, timeout_sec=300.0)


@app.api_route("/api/export{path:path}", methods=["GET", "OPTIONS"])
async def proxy_export(path: str, request: Request):
    return await forward_request(VOCAB_URL, request)


@app.api_route("/api/vocab{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_vocab(path: str, request: Request):
    return await forward_request(VOCAB_URL, request)


@app.api_route("/api/correct/fast-stream", methods=["POST", "OPTIONS"])
async def proxy_correct_fast_stream(request: Request):
    if request.method == "OPTIONS":
        return await forward_request(COACH_URL, request)

    url = f"{COACH_URL}{request.url.path}"
    if request.url.query:
        url += f"?{request.url.query}"
    headers = dict(request.headers)
    headers.pop("host", None)
    headers.pop("content-length", None)
    headers.pop("accept-encoding", None)
    body = await request.body()

    client = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=5.0))
    stream_cm = client.stream(method=request.method, url=url, headers=headers, content=body)
    try:
        resp = await stream_cm.__aenter__()
    except Exception as e:
        await client.aclose()
        logger.error(f"Error streaming {request.method} {url}: {e}")
        return JSONResponse(
            {"error": "Upstream service unreachable", "details": str(e), "target": COACH_URL},
            status_code=status.HTTP_502_BAD_GATEWAY,
        )

    async def iter_upstream():
        try:
            async for chunk in resp.aiter_raw():
                if chunk:
                    yield chunk
        finally:
            await stream_cm.__aexit__(None, None, None)
            await client.aclose()

    return StreamingResponse(
        iter_upstream(),
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "text/event-stream"),
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@app.api_route("/api/correct/details", methods=["POST", "OPTIONS"])
async def proxy_correct_details(request: Request):
    return await forward_request(COACH_URL, request)


@app.api_route("/api/correct", methods=["POST", "OPTIONS"])
async def proxy_correct(request: Request):
    return await forward_request(COACH_URL, request)


@app.api_route("/api/word", methods=["POST", "OPTIONS"])
async def proxy_word(request: Request):
    return await forward_request(COACH_URL, request)


@app.api_route("/api/ask", methods=["POST", "OPTIONS"])
async def proxy_ask(request: Request):
    return await forward_request(COACH_URL, request)


@app.api_route("/api/turns{path:path}", methods=["GET", "POST", "DELETE", "OPTIONS"])
async def proxy_turns(path: str, request: Request):
    return await forward_request(COACH_URL, request)


def _strip_coach_prefix(request: Request) -> str:
    p = request.url.path
    return p[6:] if p.startswith("/coach/") else p


@app.api_route("/api/clips{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def proxy_clips(path: str, request: Request):
    return await forward_request(COACH_URL, request)


@app.api_route("/coach/api/clips{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def proxy_coach_prefixed_clips(path: str, request: Request):
    return await forward_request(COACH_URL, request, custom_path=_strip_coach_prefix(request))


@app.api_route("/api/history", methods=["GET", "OPTIONS"])
async def proxy_history(request: Request):
    return await forward_request(COACH_URL, request)


@app.api_route("/api/radar", methods=["GET", "OPTIONS"])
async def proxy_radar(request: Request):
    return await forward_request(COACH_URL, request)


@app.post("/api/backup/telegram")
async def proxy_telegram_backup(request: Request):
    res1 = await forward_request(COACH_URL, request)
    res2 = await forward_request(VOCAB_URL, request)
    return {
        "status": "success",
        "german_coach_backup": res1.status_code == 200,
        "vocab_tutor_backup": res2.status_code == 200,
    }


@app.get("/api/backup/download")
@app.get("/api/backup/download-raw")
async def proxy_backup_download(request: Request):
    return await forward_request(VOCAB_URL, request)


@app.api_route("/api/config", methods=["GET", "OPTIONS"])
async def proxy_coach_config(request: Request):
    return await forward_request(COACH_URL, request)


@app.api_route("/api/stt{path:path}", methods=["GET", "POST", "OPTIONS"])
async def proxy_coach_stt(path: str, request: Request):
    return await forward_request(COACH_URL, request)


@app.api_route("/api/translate/direct", methods=["POST", "OPTIONS"])
async def proxy_translate_direct(request: Request):
    return await forward_request(COACH_URL, request)


@app.api_route("/api/translate{path:path}", methods=["GET", "POST", "OPTIONS"])
async def proxy_translate(path: str, request: Request):
    return await forward_request(VOCAB_URL, request)


@app.api_route("/vocab/api/translate{path:path}", methods=["GET", "POST", "OPTIONS"])
async def proxy_vocab_prefixed_translate(path: str, request: Request):
    return await forward_request(VOCAB_URL, request, custom_path=_strip_vocab_prefix(request))


@app.api_route("/api/tts", methods=["GET", "HEAD", "OPTIONS"])
async def proxy_tts(request: Request):
    return await forward_request(VOCAB_URL, request)


@app.api_route("/vocab/api/tts", methods=["GET", "HEAD", "OPTIONS"])
async def proxy_vocab_prefixed_tts(request: Request):
    return await forward_request(VOCAB_URL, request, custom_path=_strip_vocab_prefix(request))


@app.api_route("/api/tts/export-mp3", methods=["POST", "OPTIONS"])
@app.api_route("/api/tts/export-mp3/{job_id}/status", methods=["GET", "HEAD", "OPTIONS"])
@app.api_route("/api/tts/export-mp3/{job_id}/cancel", methods=["POST", "OPTIONS"])
async def proxy_tts_export_control(request: Request, job_id: Optional[str] = None):
    return await forward_request(VOCAB_URL, request)


@app.api_route("/api/tts/export-mp3/{job_id}/download", methods=["GET", "HEAD", "OPTIONS"])
async def proxy_tts_export_download(job_id: str, request: Request):
    return await forward_streaming_request(VOCAB_URL, request, timeout_sec=300.0)


@app.api_route("/vocab/api/tts/export-mp3", methods=["POST", "OPTIONS"])
@app.api_route("/vocab/api/tts/export-mp3/{job_id}/status", methods=["GET", "HEAD", "OPTIONS"])
@app.api_route("/vocab/api/tts/export-mp3/{job_id}/cancel", methods=["POST", "OPTIONS"])
async def proxy_vocab_prefixed_tts_export_control(request: Request, job_id: Optional[str] = None):
    return await forward_request(VOCAB_URL, request, custom_path=_strip_vocab_prefix(request))


@app.api_route("/vocab/api/tts/export-mp3/{job_id}/download", methods=["GET", "HEAD", "OPTIONS"])
async def proxy_vocab_prefixed_tts_export_download(job_id: str, request: Request):
    return await forward_streaming_request(VOCAB_URL, request, custom_path=_strip_vocab_prefix(request), timeout_sec=300.0)


# ============================================================================
# English API Routing (Dynamic Isolated English Services; preferred :8086 and :8001)
# ============================================================================

def _strip_en_prefix(request: Request) -> str:
    p = request.url.path
    return p[3:] if p.startswith("/en/") else p


@app.api_route("/en/api/documents{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_en_documents(path: str, request: Request):
    return await forward_request(EN_VOCAB_URL, request, custom_path=_strip_en_prefix(request))


@app.api_route("/en/api/words{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_en_words(path: str, request: Request):
    return await forward_request(EN_VOCAB_URL, request, custom_path=_strip_en_prefix(request))


@app.api_route("/en/api/upload{path:path}", methods=["GET", "POST", "OPTIONS"])
async def proxy_en_upload(path: str, request: Request):
    return await forward_request(EN_VOCAB_URL, request, custom_path=_strip_en_prefix(request))


@app.api_route("/en/api/export{path:path}", methods=["GET", "OPTIONS"])
async def proxy_en_export(path: str, request: Request):
    return await forward_request(EN_VOCAB_URL, request, custom_path=_strip_en_prefix(request))


@app.api_route("/en/api/vocab{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_en_vocab(path: str, request: Request):
    return await forward_request(EN_VOCAB_URL, request, custom_path=_strip_en_prefix(request))


@app.api_route("/en/api/backup{path:path}", methods=["GET", "POST", "OPTIONS"])
async def proxy_en_backup(path: str, request: Request):
    if path == "/telegram":
        res1 = await forward_request(EN_COACH_URL, request, custom_path="/api/backup/telegram")
        res2 = await forward_request(EN_VOCAB_URL, request, custom_path="/api/backup")
        return {
            "status": "success",
            "english_coach_backup": res1.status_code == 200,
            "english_vocab_backup": res2.status_code == 200,
        }
    return await forward_request(EN_VOCAB_URL, request, custom_path=_strip_en_prefix(request))


@app.get("/en/api/version")
async def proxy_en_version(request: Request):
    return await forward_request(EN_VOCAB_URL, request, custom_path="/api/version")


@app.api_route("/en/api/correct", methods=["POST", "OPTIONS"])
async def proxy_en_correct(request: Request):
    return await forward_request(EN_COACH_URL, request, custom_path="/api/correct")


@app.api_route("/en/api/word", methods=["POST", "OPTIONS"])
async def proxy_en_word(request: Request):
    return await forward_request(EN_COACH_URL, request, custom_path="/api/word")


@app.api_route("/en/api/ask", methods=["POST", "OPTIONS"])
async def proxy_en_ask(request: Request):
    return await forward_request(EN_COACH_URL, request, custom_path="/api/ask")


@app.api_route("/en/api/turns{path:path}", methods=["GET", "POST", "DELETE", "OPTIONS"])
async def proxy_en_turns(path: str, request: Request):
    return await forward_request(EN_COACH_URL, request, custom_path=_strip_en_prefix(request))


@app.api_route("/en/api/clips{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def proxy_en_clips(path: str, request: Request):
    return await forward_request(EN_COACH_URL, request, custom_path=_strip_en_prefix(request))


@app.api_route("/en/api/history", methods=["GET", "OPTIONS"])
async def proxy_en_history(request: Request):
    return await forward_request(EN_COACH_URL, request, custom_path="/api/history")


@app.api_route("/en/api/radar", methods=["GET", "OPTIONS"])
async def proxy_en_radar(request: Request):
    return await forward_request(EN_COACH_URL, request, custom_path="/api/radar")


@app.get("/en/api/health")
async def proxy_en_health(request: Request):
    return await forward_request(EN_COACH_URL, request, custom_path="/api/health")


# ============================================================================
# Shared Health Endpoints
# ============================================================================

@app.get("/health")
def simple_health():
    return {
        "status": "ok",
        "service": "videos1_portal",
        "platform": "Unified Dual-Language Platform",
        "integrated_apps": [
            "Vocab Tutor (DE)",
            "German Coach (DE)",
            "English Vocab (EN)",
            "English Coach (EN)",
        ],
    }


@app.get("/api/health")
async def comprehensive_health():
    de_vocab_ok, de_coach_ok, en_vocab_ok, en_coach_ok = await asyncio.gather(
        check_service(VOCAB_URL, "/health", expected_service="sprechen1_vocab_tutor"),
        check_service(COACH_URL, "/api/health", expected_service="german_coach"),
        check_service(EN_VOCAB_URL, "/health", expected_service="english_vocab_tutor"),
        check_service(EN_COACH_URL, "/api/health", expected_service="english_coach"),
    )
    all_ok = de_vocab_ok and de_coach_ok and en_vocab_ok and en_coach_ok
    return {
        "status": "healthy" if all_ok else "degraded",
        "service": "videos1_portal",
        "platform": "Unified Dual-Language Platform",
        "port": _current_portal_port(),
        "vocab_tutor": {
            "name": "Vocab Tutor (DE)",
            "url": VOCAB_URL,
            "status": "healthy" if de_vocab_ok else "unreachable",
        },
        "german_coach": {
            "name": "German Coach (DE)",
            "url": COACH_URL,
            "status": "healthy" if de_coach_ok else "unreachable",
        },
        "english_vocab": {
            "name": "English Vocab (EN)",
            "url": EN_VOCAB_URL,
            "status": "healthy" if en_vocab_ok else "unreachable",
        },
        "english_coach": {
            "name": "English Coach (EN)",
            "url": EN_COACH_URL,
            "status": "healthy" if en_coach_ok else "unreachable",
        },
    }
