import pytest
from fastapi.testclient import TestClient
from app.main import app

@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client

def test_unified_portal_home(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "no-cache" in response.headers.get("cache-control", "")
    assert "المنصة الألمانية الشاملة" in response.text
    assert "lang-btn-de" in response.text
    assert "lang-btn-en" in response.text
    assert "tab-btn-vocab" in response.text
    assert "tab-btn-coach" in response.text
    assert "/en/vocab/" in response.text
    assert "/en/coach/" in response.text
    assert '<header id="master-header" class="hidden">' in response.text
    assert 'id="collapsed-mini-bar"' in response.text
    assert 'height: 28px;' in response.text
    assert 'id="mini-tab-vocab"' in response.text
    assert 'id="mini-tab-coach"' in response.text
    assert 'id="mini-expand-btn"' in response.text
    assert "📚 بنك المفردات" in response.text
    assert "🎙️ مدرب المحادثة" in response.text
    assert "vocab-header-collapse" not in response.text

def test_vocab_view(client):
    response = client.get("/vocab/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Vocab Tutor" in response.text
    assert "Vocab Tutor (v49)" in response.text
    assert "doc-enrich-progress-strip" in response.text
    assert "isBareGrammarCaseToken" in response.text

def test_coach_static_assets(client):
    res_css = client.get("/static/styles.css")
    assert res_css.status_code == 200
    assert "text/css" in res_css.headers["content-type"]
    assert "diff-corrected-highlight" in res_css.text
    assert "btn-mic-stop" in res_css.text
    assert "strike-grammar" in res_css.text
    assert "strike-logic" in res_css.text
    assert "strike-style" in res_css.text
    assert "sec2-error-card" in res_css.text
    assert "badge-trap" in res_css.text

    res_js = client.get("/static/app.js")
    assert res_js.status_code == 200
    assert "javascript" in res_js.headers["content-type"]
    assert "diff-corrected-highlight" in res_js.text
    assert "resetMicSilenceTimer" in res_js.text
    assert "btnMicStop" in res_js.text
    assert "tab-btn-direct" in res_js.text
    assert "tab-btn-native" in res_js.text
    assert "strike-logic" in res_js.text
    assert "sec4Filter" in res_js.text
    assert "setCoachMenuOpen" in res_js.text
    assert "fetchCorrectionDetailsAsync" in res_js.text
    assert "submitFastStreamCorrection" in res_js.text
    assert "MIC_IDLE_AUTOSTOP_MS = 10000" in res_js.text
    assert "DIRECT_TRANS_FINAL_COALESCE_MS = 150" in res_js.text
    assert "DIRECT_TRANS_PAUSE_DEBOUNCE_MS = 500" in res_js.text
    assert "buildDirectTranslationKey" in res_js.text
    assert "flushPendingDirectTranslationIfAny" in res_js.text
    assert "matchesResetVoiceCommand" in res_js.text
    assert "matchLanguageSwitchCommand" in res_js.text
    assert "detectDominantTextScript" in res_js.text
    assert "playVoiceCue" in res_js.text
    assert "updateMicHeardPreview" in res_js.text
    assert "micSessionId" in res_js.text
    assert "TAIL_DE_TO_AR_RE" in res_js.text
    assert "TAIL_AR_TO_DE_RE" in res_js.text
    assert "speechResultOffset" in res_js.text

def test_coach_view(client):
    response = client.get("/coach/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "German Coach" in response.text
    assert "(v57)" in response.text
    assert "mic-heard-pill" in response.text
    fav = client.get("/favicon.ico")
    assert fav.status_code == 200
    assert "svg" in fav.headers.get("content-type", "")
    assert "mode-tab-de-ar" in response.text
    assert "mode-tab-ar-de" in response.text
    assert "input-primary-row" in response.text
    assert "input-stop-row" not in response.text
    assert "btn-icon-compact" in response.text
    assert "chk-auto-correct" in response.text
    assert "btn-stop-speech" in response.text
    for removed in ("btn-engine-whisper", "btn-engine-browser", "examples-quick-bar", "session-stats-bar", "live-modes-bar"):
        assert removed not in response.text
    assert "tab-btn-fast" in response.text
    assert "fast-words-bar" in response.text
    assert "DE Coach" in response.text
    assert "toggle-coach-menu-btn" in response.text
    assert "coach-tools-drawer" in response.text
    assert "silence-delay-select" in response.text
    assert "btn-mic-stop" in response.text
    assert "tone-select" in response.text
    assert "sec2-legend-bar" in response.text
    assert "tab-btn-direct" in response.text
    assert "tab-btn-native" in response.text
    assert "sec4-filter-bar" in response.text

def test_health_endpoints(client):
    res_simple = client.get("/health")
    assert res_simple.status_code == 200
    assert res_simple.json()["status"] == "ok"
    assert res_simple.json()["service"] == "videos1_portal"

    res_version = client.get("/api/version")
    assert res_version.status_code == 200
    data = res_version.json()
    for k in ("vocab_tutor_version", "german_coach_version", "english_vocab_version", "english_coach_version", "current_tag"):
        assert k in data and str(data[k]).startswith("v")


def test_tts_and_translate_proxy_routes_registered():
    from app.main import app as portal_app
    paths = {getattr(r, "path", "") for r in portal_app.routes}
    assert "/api/tts" in paths
    assert "/api/translate{path:path}" in paths
    assert "/api/translate/direct" in paths
    assert "/api/stt{path:path}" in paths
    assert "/api/config" in paths
    assert "/api/correct" in paths
    assert "/api/correct/details" in paths
    assert "/api/correct/fast-stream" in paths


def test_pwa_manifest_service_worker_icons_and_portal_wiring(client):
    import struct

    # 1. Manifest
    res_manifest = client.get("/manifest.webmanifest")
    assert res_manifest.status_code == 200
    assert "application/manifest+json" in res_manifest.headers.get("content-type", "")
    manifest = res_manifest.json()
    assert manifest["id"] == "/"
    assert manifest["short_name"] == "DE Coach"
    assert manifest["display"] == "standalone"
    assert manifest["start_url"] == "/"
    assert manifest["scope"] == "/"
    assert manifest["background_color"] == "#0f172a"
    assert manifest["theme_color"] == "#0f172a"
    icon_purposes = {(ic["src"], ic["sizes"], ic["purpose"]) for ic in manifest["icons"]}
    assert ("/static/icons/icon-192.png", "192x192", "any") in icon_purposes
    assert ("/static/icons/icon-512.png", "512x512", "any") in icon_purposes
    assert ("/static/icons/icon-maskable-512.png", "512x512", "maskable") in icon_purposes

    # 2. Stream-safe Service Worker
    res_sw = client.get("/sw.js")
    assert res_sw.status_code == 200
    assert "javascript" in res_sw.headers.get("content-type", "")
    assert "no-cache" in res_sw.headers.get("cache-control", "")
    assert res_sw.headers.get("service-worker-allowed") == "/"
    sw_text = res_sw.text
    assert "self.skipWaiting()" in sw_text
    assert "self.clients.claim()" in sw_text
    for required_bypass in ("p.startsWith('/api/')", "p.startsWith('/vocab/')", "p.startsWith('/coach/')", "text/event-stream", "req.method !== 'GET'"):
        assert required_bypass in sw_text

    # 3. PNG Icons & exact dimensions from PNG IHDR
    expected_icons = {
        "/static/icons/icon-192.png": (192, 192),
        "/static/icons/icon-512.png": (512, 512),
        "/static/icons/icon-maskable-512.png": (512, 512),
        "/static/icons/apple-touch-icon.png": (180, 180),
    }
    for url, (exp_w, exp_h) in expected_icons.items():
        res_ic = client.get(url)
        assert res_ic.status_code == 200
        assert res_ic.headers.get("content-type") == "image/png"
        data = res_ic.content
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        w, h = struct.unpack(">II", data[16:24])
        assert (w, h) == (exp_w, exp_h)

    # 4. Portal HTML PWA meta, iframe mic allow attribute & collapsed mini-bar cleanliness
    html = client.get("/").text
    assert '<link rel="manifest" href="/manifest.webmanifest">' in html
    assert '<link rel="apple-touch-icon" href="/static/icons/apple-touch-icon.png">' in html
    assert "navigator.serviceWorker.register('/sw.js'" in html
    assert 'allow="microphone; autoplay; clipboard-read; clipboard-write"' in html
    assert html.count('allow="microphone; autoplay; clipboard-read; clipboard-write"') == 7
    assert "v111" in html

    mini_start = html.index('<div id="collapsed-mini-bar"')
    mini_end = html.index('</div>', mini_start)
    mini_block = html[mini_start:mini_end]
    assert "btn-pwa-install" not in mini_block
    assert "btn-pwa-install" in html[:mini_start]

    assert client.get("/api/version").json()["current_tag"] == "v111"


def test_portal_no_cache_headers_and_versioned_iframes(client):
    for route in ("/", "/vocab/", "/coach/", "/sentences/", "/audio-trimmer/", "/reader/"):
        res = client.get(route)
        assert res.status_code == 200
        cc = res.headers.get("cache-control", "")
        assert "no-store" in cc
        assert "no-cache" in cc
        assert "max-age=0" in cc
        assert res.headers.get("pragma") == "no-cache"
        assert res.headers.get("expires") == "0"

    html = client.get("/").text
    for expected_src in (
        'data-src="/vocab/?v=v111"',
        'data-src="/coach/?v=v111"',
        'data-src="/sentences/?v=v111"',
        'data-src="/audio-trimmer/?v=v111"',
        'data-src="/reader/?v=v111"',
        'data-src="/en/vocab/?v=v111"',
        'data-src="/en/coach/?v=v111"',
    ):
        assert expected_src in html
    assert "حفظ الجمل" in html
    assert 'id="tab-btn-sentences"' in html
    assert 'id="mini-tab-sentences"' in html
    assert "صوتيات جوتة" in html
    assert 'id="tab-btn-audio-trimmer"' in html
    assert 'id="mini-tab-audio-trimmer"' in html
    assert "القراءة والكتب" in html
    assert 'id="tab-btn-reader"' in html
    assert 'id="mini-tab-reader"' in html

    for zoom_tok in (
        'id="mini-zoom-out"',
        'id="mini-zoom-reset"',
        'id="mini-zoom-in"',
        'id="mini-fullscreen-btn"',
        "videos1_zoom_pct_v1",
        "portal-zoom",
        "requestFullscreen",
        "fullscreenchange",
    ):
        assert zoom_tok in html

    from scripts import launch_app

    assert launch_app.get_current_version() == "v111"
    assert launch_app.build_portal_launch_url() == "http://localhost:8095/?v=v111"
    assert "de_coach_clips_updated" in html
    assert "vocab_documents_updated" in html
    assert "portal-tab-shown" in html


def test_portal_draggable_fab_and_vocab_autoreview_ui(client):
    html = client.get("/").text
    for token in (
        "floating-quick-switch",
        "fab-drag-overlay",
        "videos1_fab_pos_v1",
        "videos1_fab_hidden_v1",
        "btn-fab-toggle",
        "btn-fab-reset",
        "setPointerCapture",
        "updateFloatingSwitchLabel",
    ):
        assert token in html

    vocab_html = client.get("/vocab/").text
    for token in (
        "auto-review-toggle-btn",
        "auto-review-dock",
        "vocab_autoplay_prefs_v1",
        "buildGroupReviewStripHTML",
        "rotation-review-toggle-btn",
        "rotation-review-count-pill",
        "clipboard-mode-bar",
        "clip-deck-filter-all",
        "clip-deck-filter-special",
        "clip-deck-back-btn",
        "openClipboardCardsMode",
        "buildClipboardCardHTML",
        "cache: 'no-store'",
        "data-clip-enrich",
        "data-clip-delete",
        "data-clip-toggle-special",
        "#111827 !important",
        "word-jump-popover",
        "vocab_last_pos_v1",
        "isRestoringPosition",
        "jumpToCardIndex",
    ):
        assert token in vocab_html
    assert "data-companion-review-slot" not in vocab_html
    assert "renderCompanionReviewBoxHTML" not in vocab_html

    stats_res = client.get("/api/documents/1/review-sentences/stats")
    assert stats_res.status_code == 200
    assert "total_words" in stats_res.json()

    batch_empty = client.post(
        "/api/documents/1/review-sentences/batch",
        json={"word_ids": []},
    )
    assert batch_empty.status_code == 200
    assert batch_empty.json()["items"] == {}


def test_portal_rotation_pool_proxy_routes_and_no_cache(client):
    from unittest.mock import AsyncMock, patch
    from fastapi.responses import JSONResponse

    mocked_resp = JSONResponse(
        content={"doc_id": 1, "source": "all", "items": [], "counts": {"total": 0}},
        status_code=200,
    )
    with patch("app.main.forward_request", new=AsyncMock(return_value=mocked_resp)) as mock_fwd:
        res_direct = client.get("/api/documents/1/rotation-pool?source=all")
        assert res_direct.status_code == 200
        assert "no-store" in res_direct.headers.get("cache-control", "")

        res_prefixed = client.get("/vocab/api/documents/1/rotation-pool?source=clipboard")
        assert res_prefixed.status_code == 200
        assert "no-store" in res_prefixed.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[1].kwargs["custom_path"] == "/api/documents/1/rotation-pool"

        res_gen = client.post("/vocab/api/rotation-pool/generate-missing-clips", json={"doc_id": 1})
        assert res_gen.status_code == 200
        assert "no-store" in res_gen.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[2].kwargs["custom_path"] == "/api/rotation-pool/generate-missing-clips"

        res_ms_get = client.get("/vocab/api/memory-sentences")
        assert res_ms_get.status_code == 200
        assert "no-store" in res_ms_get.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[3].kwargs["custom_path"] == "/api/memory-sentences"

        res_ms_post = client.post("/api/memory-sentences", json={"text_de": "Hallo Welt."})
        assert res_ms_post.status_code == 200
        assert "no-store" in res_ms_post.headers.get("cache-control", "")

        res_ms_put = client.put("/vocab/api/memory-sentences/1/edit", json={"raw_text_de": "Hallo\nWelt."})
        assert res_ms_put.status_code == 200
        assert "no-store" in res_ms_put.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[5].kwargs["custom_path"] == "/api/memory-sentences/1/edit"

        res_at_direct = client.get("/api/audio-trimmer/items")
        assert res_at_direct.status_code == 200
        assert "no-store" in res_at_direct.headers.get("cache-control", "")

        res_at_pref = client.get("/vocab/api/audio-trimmer/items")
        assert res_at_pref.status_code == 200
        assert "no-store" in res_at_pref.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[7].kwargs["custom_path"] == "/api/audio-trimmer/items"
        assert mock_fwd.await_args_list[7].kwargs["timeout_sec"] == 320.0

        res_b2_ext = client.post("/api/b2-extractor/extract", json={"text_de": "Hallo Welt."})
        assert res_b2_ext.status_code == 200
        assert "no-store" in res_b2_ext.headers.get("cache-control", "")

        res_b2_pref = client.post("/vocab/api/b2-extractor/create-document", json={"title": "T", "items": []})
        assert res_b2_pref.status_code == 200
        assert "no-store" in res_b2_pref.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[9].kwargs["custom_path"] == "/api/b2-extractor/create-document"
        assert mock_fwd.await_args_list[9].kwargs["timeout_sec"] == 180.0

        res_tr_get = client.get("/api/audio-trimmer/items/1/transcript")
        assert res_tr_get.status_code == 200
        assert "no-store" in res_tr_get.headers.get("cache-control", "")

        res_tr_post = client.post("/vocab/api/audio-trimmer/items/1/transcribe", json={"force": False})
        assert res_tr_post.status_code == 200
        assert "no-store" in res_tr_post.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[11].kwargs["custom_path"] == "/api/audio-trimmer/items/1/transcribe"
        assert mock_fwd.await_args_list[11].kwargs["timeout_sec"] == 320.0

        res_vq_tr = client.post("/vocab/api/translate/quick", json={"text": "bloßer"})
        assert res_vq_tr.status_code == 200
        assert "no-store" in res_vq_tr.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[12].kwargs["custom_path"] == "/api/translate/quick"

        res_clips_direct = client.post("/api/clips", json={"text": "der Verdacht", "is_special": True})
        assert res_clips_direct.status_code == 200
        assert "no-store" in res_clips_direct.headers.get("cache-control", "")

        res_clips_pref = client.post("/coach/api/clips", json={"text": "der Verdacht", "is_special": True})
        assert res_clips_pref.status_code == 200
        assert "no-store" in res_clips_pref.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[14].kwargs["custom_path"] == "/api/clips"

        res_b2_vocab_ext = client.post("/vocab/api/b2-extractor/extract", json={"text_de": "Hallo Welt."})
        assert res_b2_vocab_ext.status_code == 200
        assert "no-store" in res_b2_vocab_ext.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[15].kwargs["custom_path"] == "/api/b2-extractor/extract"
        assert mock_fwd.await_args_list[15].kwargs["timeout_sec"] == 180.0

        res_b2_vocab_exp = client.post("/vocab/api/b2-extractor/export", json={"title": "T", "format": "csv", "items": []})
        assert res_b2_vocab_exp.status_code == 200
        assert "no-store" in res_b2_vocab_exp.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[16].kwargs["custom_path"] == "/api/b2-extractor/export"

        res_at_vget = client.get("/api/audio-trimmer/items/1/vocab")
        assert res_at_vget.status_code == 200
        assert "no-store" in res_at_vget.headers.get("cache-control", "")

        res_at_vpost = client.post("/vocab/api/audio-trimmer/items/1/extract-vocab", json={"force": False})
        assert res_at_vpost.status_code == 200
        assert "no-store" in res_at_vpost.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[18].kwargs["custom_path"] == "/api/audio-trimmer/items/1/extract-vocab"
        assert mock_fwd.await_args_list[18].kwargs["timeout_sec"] == 320.0

        res_pl_prev = client.post("/vocab/api/audio-trimmer/playlist-preview", json={"url": "https://www.youtube.com/playlist?list=PL123456"})
        assert res_pl_prev.status_code == 200
        assert "no-store" in res_pl_prev.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[19].kwargs["custom_path"] == "/api/audio-trimmer/playlist-preview"

        res_pl_start = client.post("/api/audio-trimmer/playlist-jobs", json={"videos": []})
        assert res_pl_start.status_code == 200
        assert "no-store" in res_pl_start.headers.get("cache-control", "")

        res_pl_act = client.get("/vocab/api/audio-trimmer/playlist-jobs/active")
        assert res_pl_act.status_code == 200
        assert "no-store" in res_pl_act.headers.get("cache-control", "")

        res_pl_can = client.post("/vocab/api/audio-trimmer/playlist-jobs/1/cancel")
        assert res_pl_can.status_code == 200
        assert "no-store" in res_pl_can.headers.get("cache-control", "")

        res_pl_res = client.post("/vocab/api/audio-trimmer/items/resume-pending")
        assert res_pl_res.status_code == 200
        assert "no-store" in res_pl_res.headers.get("cache-control", "")

    # Verify GET /api/clips proxy forwards all 125+ items without truncation and with no-store
    def _make_mock_125(*_a, **_kw):
        return JSONResponse(
            content={
                "total": 125,
                "special_total": 41,
                "items": [{"id": i, "text": f"Wort_{i}", "arabic_meaning": f"معنى_{i}", "is_special": i <= 41} for i in range(125, 0, -1)],
            },
            status_code=200,
        )

    with patch("app.main.forward_request", new=AsyncMock(side_effect=_make_mock_125)):
        res_clips_all = client.get("/api/clips")
        assert res_clips_all.status_code == 200
        assert "no-store" in res_clips_all.headers.get("cache-control", "")
        payload_125 = res_clips_all.json()
        assert payload_125["total"] == 125
        assert len(payload_125["items"]) == 125

        res_clips_coach = client.get("/coach/api/clips")
        assert res_clips_coach.status_code == 200
        assert "no-store" in res_clips_coach.headers.get("cache-control", "")
        assert len(res_clips_coach.json()["items"]) == 125


def test_portal_reader_tab_assets_and_streaming_range_proxy(client):
    import httpx
    from unittest.mock import patch

    # 1. Verify /reader/ and vendored PDF.js assets served directly from portal with proper headers
    r_page = client.get("/reader/")
    assert r_page.status_code == 200
    assert "no-store" in r_page.headers.get("cache-control", "")
    assert "/static/vendor/pdfjs/pdf.min.mjs" in r_page.text
    assert "de_coach_clips_updated" in r_page.text
    assert "ترجمة القطعة في السياق" in r_page.text
    for trap_tok in (
        "direction: ltr !important;",
        ".textLayer .endOfContent",
        ".textLayer .endOfContent.active",
        "selectionchange",
        "pointerdown",
        "pointerup",
        "pointer-events: none;",
        "handleReaderScrollDismiss",
        "handleGlobalPointerOrMouseDown",
    ):
        assert trap_tok in r_page.text

    r_mjs = client.get("/static/vendor/pdfjs/pdf.min.mjs")
    assert r_mjs.status_code == 200
    assert "javascript" in r_mjs.headers.get("content-type", "").lower()

    r_worker = client.get("/static/vendor/pdfjs/pdf.worker.min.mjs")
    assert r_worker.status_code == 200
    assert "javascript" in r_worker.headers.get("content-type", "").lower()

    r_css = client.get("/static/vendor/pdfjs/pdf_viewer.css")
    assert r_css.status_code == 200
    assert "css" in r_css.headers.get("content-type", "").lower()

    # 2. Verify /api/reader/* and /vocab/api/reader/* streaming proxy preserves Range & 206 + no-store
    fake_pdf = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF"
    captured_requests = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        import gzip
        import json as _json

        captured_requests.append((request.method, str(request.url), dict(request.headers)))
        if request.url.path == "/api/reader/documents/7/file":
            rng = request.headers.get("range", "")
            if rng == "bytes=0-10":
                return httpx.Response(
                    206,
                    content=fake_pdf[:11],
                    headers={
                        "Content-Type": "application/pdf",
                        "Accept-Ranges": "bytes",
                        "Content-Range": f"bytes 0-10/{len(fake_pdf)}",
                        "Content-Length": "11",
                    },
                )
        if request.url.path == "/api/reader/documents" and request.method == "GET":
            raw_json = _json.dumps({"items": [{"id": 1, "title": "Compressed List " + ("x" * 600)}]}).encode("utf-8")
            gz_bytes = gzip.compress(raw_json)
            return httpx.Response(
                200,
                content=gz_bytes,
                headers={
                    "Content-Type": "application/json",
                    "Content-Encoding": "gzip",
                    "Content-Length": str(len(gz_bytes)),
                },
            )
        return httpx.Response(200, json={"ok": True, "path": request.url.path})

    transport = httpx.MockTransport(mock_handler)
    real_async_client = httpx.AsyncClient

    def patched_async_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    with patch("app.main.httpx.AsyncClient", side_effect=patched_async_client):
        res_206 = client.get(
            "/vocab/api/reader/documents/7/file",
            headers={"Range": "bytes=0-10"},
        )
        assert res_206.status_code == 206
        assert "no-store" in res_206.headers.get("cache-control", "")
        assert res_206.headers.get("accept-ranges") == "bytes"
        assert res_206.headers.get("content-range") == f"bytes 0-10/{len(fake_pdf)}"
        assert res_206.content == fake_pdf[:11]

        res_docs = client.get("/api/reader/documents")
        assert res_docs.status_code == 200
        assert "no-store" in res_docs.headers.get("cache-control", "")
        assert res_docs.json()["items"][0]["id"] == 1

        # 3. Verify all OCR, search, batch & Lesen Coach proxy routes forward cleanly with Cache-Control: no-store
        for method, proxy_url, expected_upstream in (
            ("GET", "/vocab/api/reader/documents/7/pages/1/ocr", "/api/reader/documents/7/pages/1/ocr"),
            ("POST", "/vocab/api/reader/documents/7/pages/1/ocr", "/api/reader/documents/7/pages/1/ocr"),
            ("POST", "/vocab/api/reader/documents/7/pages/1/ocr-cleanup", "/api/reader/documents/7/pages/1/ocr-cleanup"),
            ("POST", "/vocab/api/reader/documents/7/ocr-batch", "/api/reader/documents/7/ocr-batch"),
            ("GET", "/vocab/api/reader/documents/7/ocr-batch/status", "/api/reader/documents/7/ocr-batch/status"),
            ("POST", "/vocab/api/reader/documents/7/ocr-batch/cancel", "/api/reader/documents/7/ocr-batch/cancel"),
            ("POST", "/vocab/api/reader/translate-passage", "/api/reader/translate-passage"),
            ("GET", "/vocab/api/reader/documents/7/search?q=Test", "/api/reader/documents/7/search"),
            ("GET", "/vocab/api/reader/documents/7/answer-key", "/api/reader/documents/7/answer-key"),
            ("POST", "/vocab/api/reader/documents/7/answer-key", "/api/reader/documents/7/answer-key"),
            ("POST", "/vocab/api/reader/documents/7/lesen-prompt", "/api/reader/documents/7/lesen-prompt"),
            ("POST", "/vocab/api/reader/documents/7/lesen-import-json", "/api/reader/documents/7/lesen-import-json"),
            ("GET", "/vocab/api/reader/documents/7/lesen-analyses", "/api/reader/documents/7/lesen-analyses"),
            ("POST", "/vocab/api/reader/lesen-analyses/12/refresh-triggers", "/api/reader/lesen-analyses/12/refresh-triggers"),
            ("GET", "/vocab/api/reader/lesen-analyses/12/drawings", "/api/reader/lesen-analyses/12/drawings"),
            ("POST", "/vocab/api/reader/lesen-analyses/12/drawings", "/api/reader/lesen-analyses/12/drawings"),
            ("DELETE", "/vocab/api/reader/lesen-drawings/99", "/api/reader/lesen-drawings/99"),
            ("DELETE", "/vocab/api/reader/lesen-analyses/12/drawings", "/api/reader/lesen-analyses/12/drawings"),
            ("GET", "/api/reader/lesen-analyses/12/drawings", "/api/reader/lesen-analyses/12/drawings"),
            ("POST", "/api/reader/lesen-analyses/12/drawings", "/api/reader/lesen-analyses/12/drawings"),
            ("DELETE", "/api/reader/lesen-drawings/99", "/api/reader/lesen-drawings/99"),
            ("DELETE", "/vocab/api/reader/lesen-analyses/12", "/api/reader/lesen-analyses/12"),
            ("POST", "/vocab/api/reader/lesen-analyses/12/ask", "/api/reader/lesen-analyses/12/ask"),
            ("GET", "/vocab/api/reader/lesen-analyses/12/card-notes", "/api/reader/lesen-analyses/12/card-notes"),
            ("POST", "/vocab/api/reader/lesen-analyses/12/card-notes", "/api/reader/lesen-analyses/12/card-notes"),
            ("PATCH", "/vocab/api/reader/lesen-card-notes/55", "/api/reader/lesen-card-notes/55"),
            ("DELETE", "/vocab/api/reader/lesen-card-notes/55", "/api/reader/lesen-card-notes/55"),
            ("POST", "/api/reader/lesen-analyses/12/ask", "/api/reader/lesen-analyses/12/ask"),
            ("GET", "/api/reader/lesen-analyses/12/card-notes", "/api/reader/lesen-analyses/12/card-notes"),
            ("POST", "/api/reader/lesen-analyses/12/card-notes", "/api/reader/lesen-analyses/12/card-notes"),
            ("PATCH", "/api/reader/lesen-card-notes/55", "/api/reader/lesen-card-notes/55"),
            ("DELETE", "/api/reader/lesen-card-notes/55", "/api/reader/lesen-card-notes/55"),
            ("POST", "/vocab/api/reader/documents/7/lesen-analyze", "/api/reader/documents/7/lesen-analyze"),
            ("GET", "/vocab/api/reader/documents/7/drawings", "/api/reader/documents/7/drawings"),
            ("GET", "/vocab/api/reader/documents/7/drawings?page_num=2", "/api/reader/documents/7/drawings"),
            ("POST", "/vocab/api/reader/documents/7/drawings", "/api/reader/documents/7/drawings"),
            ("DELETE", "/vocab/api/reader/drawings/99", "/api/reader/drawings/99"),
            ("DELETE", "/vocab/api/reader/documents/7/drawings?page_num=2", "/api/reader/documents/7/drawings"),
            ("GET", "/vocab/api/reader/documents/7/notes", "/api/reader/documents/7/notes"),
            ("GET", "/vocab/api/reader/documents/7/notes?page_num=2", "/api/reader/documents/7/notes"),
            ("POST", "/vocab/api/reader/documents/7/notes", "/api/reader/documents/7/notes"),
            ("PATCH", "/vocab/api/reader/notes/55", "/api/reader/notes/55"),
            ("DELETE", "/vocab/api/reader/notes/55", "/api/reader/notes/55"),
            ("GET", "/vocab/api/reader/documents/7/lesen-mistakes", "/api/reader/documents/7/lesen-mistakes"),
            ("POST", "/vocab/api/reader/documents/7/lesen-mistakes/toggle", "/api/reader/documents/7/lesen-mistakes/toggle"),
            ("GET", "/api/reader/documents/7/drawings", "/api/reader/documents/7/drawings"),
            ("POST", "/api/reader/documents/7/drawings", "/api/reader/documents/7/drawings"),
            ("DELETE", "/api/reader/drawings/99", "/api/reader/drawings/99"),
            ("GET", "/api/reader/documents/7/notes", "/api/reader/documents/7/notes"),
            ("POST", "/api/reader/documents/7/notes", "/api/reader/documents/7/notes"),
            ("PATCH", "/api/reader/notes/55", "/api/reader/notes/55"),
            ("DELETE", "/api/reader/notes/55", "/api/reader/notes/55"),
            ("GET", "/api/reader/documents/7/lesen-mistakes", "/api/reader/documents/7/lesen-mistakes"),
            ("POST", "/api/reader/documents/7/lesen-mistakes/toggle", "/api/reader/documents/7/lesen-mistakes/toggle"),
            ("GET", "/api/reader/documents/7/pages/2/ocr", "/api/reader/documents/7/pages/2/ocr"),
            ("POST", "/api/reader/documents/7/ocr-batch", "/api/reader/documents/7/ocr-batch"),
            ("GET", "/api/reader/documents/7/search?q=Test", "/api/reader/documents/7/search"),
            ("GET", "/vocab/api/reader/notebook/summary", "/api/reader/notebook/summary"),
            ("GET", "/vocab/api/reader/notebook/rules", "/api/reader/notebook/rules"),
            ("POST", "/vocab/api/reader/notebook/rules", "/api/reader/notebook/rules"),
            ("POST", "/vocab/api/reader/notebook/rules/reorder", "/api/reader/notebook/rules/reorder"),
            ("PATCH", "/vocab/api/reader/notebook/rules/9", "/api/reader/notebook/rules/9"),
            ("DELETE", "/vocab/api/reader/notebook/rules/9", "/api/reader/notebook/rules/9"),
            ("GET", "/vocab/api/reader/notebook/notes", "/api/reader/notebook/notes"),
            ("POST", "/vocab/api/reader/notebook/notes", "/api/reader/notebook/notes"),
            ("POST", "/vocab/api/reader/notebook/notes/reorder", "/api/reader/notebook/notes/reorder"),
            ("PATCH", "/vocab/api/reader/notebook/notes/9", "/api/reader/notebook/notes/9"),
            ("DELETE", "/vocab/api/reader/notebook/notes/9", "/api/reader/notebook/notes/9"),
            ("GET", "/vocab/api/reader/notebook/drawings", "/api/reader/notebook/drawings"),
            ("POST", "/vocab/api/reader/notebook/drawings", "/api/reader/notebook/drawings"),
            ("DELETE", "/vocab/api/reader/notebook/drawings/9", "/api/reader/notebook/drawings/9"),
            ("GET", "/api/reader/notebook/rules", "/api/reader/notebook/rules"),
            ("POST", "/api/reader/notebook/notes", "/api/reader/notebook/notes"),
            ("POST", "/api/reader/notebook/drawings", "/api/reader/notebook/drawings"),
        ):
            r_ocr = client.request(method, proxy_url, json={} if method in ("POST", "PATCH") else None)
            assert r_ocr.status_code == 200
            assert "no-store" in r_ocr.headers.get("cache-control", "")
            assert r_ocr.json()["path"] == expected_upstream

    assert captured_requests[0][1].endswith("/api/reader/documents/7/file")
    assert captured_requests[0][2].get("range") == "bytes=0-10"
    for tok in (
        "الصفحة الأصلية",
        "النص النضيف",
        "توضيح الصورة",
        "تجهيز صفحات",
        "quietPrewarmNextPage",
        "ink_dark",
        "ink_strong",
        "warm_paper",
        "getImageData",
        "putImageData",
        ".pdf-page-slot",
        "IntersectionObserver",
        "تثقيل الخط",
        "btn-copy-tesseract-cmd",
        "/search",
        "isEventInsidePopover",
        "isSingleGermanWord",
        "computeWordRectsObj",
        "data-pop-save-note",
        "🧠 مدرب Lesen",
        "👁 هايلايت الحلول",
        "نسخ برومبت الـ Teil",
        "الصق رد الـ JSON هنا...",
        "تطبيق وتلوين الكتاب",
        "exam-highlight-layer",
        "Lösungen PDF",
        "/lesen-prompt",
        "/lesen-import-json",
        "/lesen-analyses",
        "READER_COLORS",
        "📚 الكتاب ▾",
        "🎨 العرض ▾",
        "btn-dd-draw",
        "btn-select-mode",
        "btn-toggle-draw-mode",
        "btn-unified-color-picker",
        "btn-collapse-toolbar",
        "☰ الأدوات",
        "tag-margin-left",
        "tag-margin-right",
        "applyExamHighlightIsolation",
        "btn-lesen-clear-json",
        "draw-layer",
        "renderPdfPageDrawings",
        "undoLastDrawing",
        "notes-layer",
        "notes-arrows-svg",
        "btn-quick-callout",
        "btn-notes-visibility",
        "data-pop-toggle-word-note",
        "lk-green",
        "lk-yellow",
        "lk-red",
        "lk-scan-reason",
        "lk-purple-pill",
        "getLesenTierMeta",
        "trick_100",
        "hint_50",
        "comprehension",
        "🟢 تركة 100%",
        "🟡 تقريب 50%",
        "⚪ فهم سياق",
        "🟡 تقريب 50% + فخ",
        "🟢 النص:",
        "🟡 الإجابة:",
        "💡 السبب:",
        "🟣 القاعدة:",
        "isMeaningfulLesenTrigger",
        "showExamHighlights = false",
        "✗ غلطت فيه",
        "btn-lesen-filter-mistakes",
        "lesen-mistakes/toggle",
        "exam-hl-evidence-trigger",
        "exam-hl-question-trigger",
        "exam-hl-trap-trigger",
        "btn-lesen-draw-toggle",
        "lesen-draw-svg",
        "/refresh-triggers",
        "خطة وتركات هذا الجزء",
        "sourceType === 'lesen_drawer'",
        "💬 اسأل",
        "📌 ثبت كملحوظة",
        "📋 لـ Gemini",
        "/card-notes",
        "/lesen-card-notes/",
        "hasExistingDocumentYellowHighlight",
        "hasExistingLesenYellowStroke",
        "applyPopoverHighlight",
        "pop-source-caption",
        "📋 حافظة",
        "★ مميز",
        "📝 ملحوظة",
        "🔊 نطق",
        "🎨 15",
        "createOptimisticHighlightEntry",
        "persistOptimisticHighlightEntry",
        "swapHighlightOverlayId",
        "Promise.allSettled",
        "rescaleOcrTextOverlay",
        "measureOcrTextWidthPx",
        "sortOcrWordsForOverlay",
        "getPdfPageContentRect",
        "getOcrSpanNormalizedBox",
        "resolveValidPdfFocusAtLayer",
        "scheduleFitWidthReflow",
    ):
        assert tok in r_page.text
    for removed in ("draw-mini-bar", "lesen-eq-bar", "trig-pill", "الرابط اللغوي", "lesen-details-box"):
        assert removed not in r_page.text
    portal_html = client.get("/").text
    for tab_id in ("tab-btn-vocab", "tab-btn-coach", "tab-btn-sentences", "tab-btn-audio-trimmer", "tab-btn-reader"):
        assert tab_id in portal_html


def test_portal_ask_proxy_forwarding_and_silent_launcher(client, monkeypatch):
    import json
    import httpx
    from pathlib import Path
    from unittest.mock import patch
    from scripts import launch_app

    # 1. Verify /vocab/api/reader/lesen-analyses/*/ask forwards status codes (200, 429, 503) & body
    def ask_mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/reader/lesen-analyses/42/ask"
        payload = json.loads(request.content.decode("utf-8"))
        q = payload.get("question", "")
        if q == "rate_limit":
            return httpx.Response(429, json={"detail": "تم الوصول للحد المؤقت (HTTP 429)."})
        if q == "no_key":
            return httpx.Response(503, json={"detail": "مفتاح GROQ_API_KEY غير مضبوط."})
        return httpx.Response(200, json={"answer_ar": "شرح واضح بالعربي.", "provider": "groq", "model": "qwen/qwen3.8-27b", "q_num": 10})

    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(ask_mock_handler)
    with patch("app.main.httpx.AsyncClient", side_effect=lambda *a, **kw: real_async_client(*a, **{**kw, "transport": transport})):
        ok = client.post("/vocab/api/reader/lesen-analyses/42/ask", json={"q_num": 10, "question": "ليه؟"})
        assert ok.status_code == 200
        assert "no-store" in ok.headers.get("cache-control", "")
        assert ok.json()["provider"] == "groq"

        rl = client.post("/vocab/api/reader/lesen-analyses/42/ask", json={"q_num": 10, "question": "rate_limit"})
        assert rl.status_code == 429
        assert "429" in rl.json()["detail"]

        nk = client.post("/vocab/api/reader/lesen-analyses/42/ask", json={"q_num": 10, "question": "no_key"})
        assert nk.status_code == 503
        assert "GROQ_API_KEY" in nk.json()["detail"]

    # 2. Launcher health URLs use fast /health endpoints and skip spawning when already healthy
    assert all(url.endswith("/health") for *_rest, url in launch_app.SERVICES)
    spawned = []
    with patch.object(launch_app, "is_port_truly_free", return_value=False), patch.object(
        launch_app, "is_url_healthy", return_value=True
    ), patch.object(
        launch_app, "start_service_silently", side_effect=lambda *a, **kw: spawned.append((a, kw))
    ):
        assert launch_app.ensure_all_services_running(wait_timeout_sec=1.0) is True
    assert spawned == []

    # 3. Cold parallel launch spawns only missing services with explicit cwd, .env path & CREATE_NO_WINDOW
    checks = {"n": 0}

    def simulated_health(url, timeout=0.5):
        checks["n"] += 1
        return checks["n"] > 3

    popen_calls = []

    class _DummyProc:
        pass

    def fake_popen(cmd, **kwargs):
        popen_calls.append((cmd, kwargs))
        return _DummyProc()

    with patch.object(launch_app, "is_port_truly_free", return_value=True), patch.object(
        launch_app, "is_url_healthy", side_effect=simulated_health
    ), patch.object(
        launch_app.subprocess, "Popen", side_effect=fake_popen
    ):
        assert launch_app.ensure_all_services_running(wait_timeout_sec=2.0) is True

    assert len(popen_calls) == 3
    for _cmd, kw in popen_calls:
        assert kw["stdin"] == launch_app.subprocess.DEVNULL
        assert kw["stdout"] == launch_app.subprocess.DEVNULL
        assert kw["stderr"] == launch_app.subprocess.DEVNULL
        assert Path(kw["cwd"]).is_absolute()
        if launch_app.os.name == "nt":
            assert kw["creationflags"] & launch_app.subprocess.CREATE_NO_WINDOW
    portal_kw = next(kw for _cmd, kw in popen_calls if Path(kw["cwd"]) == launch_app.BASE_DIR.resolve())
    assert portal_kw["env"].get("VIDEOS1_EXTERNAL_SERVICES") == "1"
    assert "VOCAB_TUTOR_URL" in portal_kw["env"]
    assert "GERMAN_COACH_URL" in portal_kw["env"]

    # 4. Batch wrapper launches pythonw.exe detached and exits immediately (no pause)
    bat_text = (launch_app.BASE_DIR / "2_start_deutsch.bat").read_text(encoding="utf-8")
    assert "pythonw.exe" in bat_text
    assert "launch_app.py" in bat_text
    assert "\npause" not in bat_text.lower()


def test_tts_export_mp3_proxy_routes_and_no_store(client):
    from unittest.mock import AsyncMock, patch
    from fastapi.responses import JSONResponse, StreamingResponse

    from app.main import app as portal_app

    paths = {getattr(r, "path", "") for r in portal_app.routes}
    for expected_path in (
        "/api/tts/export-mp3",
        "/api/tts/export-mp3/{job_id}/status",
        "/api/tts/export-mp3/{job_id}/cancel",
        "/api/tts/export-mp3/{job_id}/download",
        "/vocab/api/tts/export-mp3",
        "/vocab/api/tts/export-mp3/{job_id}/status",
        "/vocab/api/tts/export-mp3/{job_id}/cancel",
        "/vocab/api/tts/export-mp3/{job_id}/download",
    ):
        assert expected_path in paths

    mock_json = JSONResponse(
        content={"job_id": "abc123", "status": "running", "total": 2, "completed": 1},
        status_code=200,
    )
    with patch("app.main.forward_request", new=AsyncMock(return_value=mock_json)) as mock_fwd:
        r_post = client.post("/vocab/api/tts/export-mp3", json={"items": [{"word": "das Tal"}]})
        assert r_post.status_code == 200
        assert "no-store" in r_post.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[0].kwargs["custom_path"] == "/api/tts/export-mp3"

        r_st = client.get("/vocab/api/tts/export-mp3/abc123/status")
        assert r_st.status_code == 200
        assert "no-store" in r_st.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[1].kwargs["custom_path"] == "/api/tts/export-mp3/abc123/status"

        r_can = client.post("/vocab/api/tts/export-mp3/abc123/cancel")
        assert r_can.status_code == 200
        assert "no-store" in r_can.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[2].kwargs["custom_path"] == "/api/tts/export-mp3/abc123/cancel"

    async def _fake_stream_resp(*_a, **_kw):
        async def _chunks():
            yield b"ID3\x03\x00\x00\x00\x00\x00\x00FAKE_MP3"

        return StreamingResponse(
            _chunks(),
            status_code=200,
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": 'attachment; filename="vocab_1_to_2.mp3"',
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            },
        )

    with patch("app.main.forward_streaming_request", side_effect=_fake_stream_resp) as mock_stream:
        r_dl = client.get("/vocab/api/tts/export-mp3/abc123/download")
        assert r_dl.status_code == 200
        assert "audio/mpeg" in r_dl.headers.get("content-type", "")
        assert 'attachment; filename="vocab_1_to_2.mp3"' in r_dl.headers.get("content-disposition", "")
        assert "no-store" in r_dl.headers.get("cache-control", "")
        assert r_dl.content.startswith(b"ID3")
        assert mock_stream.await_args_list[0].kwargs["custom_path"] == "/api/tts/export-mp3/abc123/download"


def test_proxy_clips_enrich_rich_and_normalize_check_no_store(client):
    """Verify portal forwards POST /api/clips/{id}/enrich-rich and /api/clips/normalize-check with no-store."""
    from unittest.mock import AsyncMock, patch
    from fastapi.responses import JSONResponse

    mock_resp_rich = JSONResponse(
        content={"id": 21, "text": "zart", "surface_form": "zarter", "synonyms": ["weich", "sanft"]},
        status_code=200,
    )
    mock_resp_chk = JSONResponse(
        content={"total": 1, "needs_normalize_count": 1, "missing_synonyms_count": 1, "items": []},
        status_code=200,
    )
    with patch("app.main.forward_request", new=AsyncMock(side_effect=[mock_resp_rich, mock_resp_chk])) as mock_fwd:
        r1 = client.post("/api/clips/21/enrich-rich", json={"force": True})
        assert r1.status_code == 200
        assert "no-store" in r1.headers.get("cache-control", "")
        assert r1.json()["text"] == "zart"

        r2 = client.post("/coach/api/clips/normalize-check")
        assert r2.status_code == 200
        assert "no-store" in r2.headers.get("cache-control", "")
        assert mock_fwd.await_args_list[1].kwargs["custom_path"] == "/api/clips/normalize-check"


def test_proxy_clips_enrich_rich_batch_no_store(client):
    """Verify portal forwards POST /api/clips/enrich-rich-batch to Coach with no-store."""
    from unittest.mock import AsyncMock, patch
    from fastapi.responses import JSONResponse

    mock_batch_resp = JSONResponse(
        content={"items": [{"id": 235, "text": "vor sich hinarbeiten"}], "processed_count": 1, "remaining_ids": [], "rate_limited": False},
        status_code=200,
    )
    with patch("app.main.forward_request", new=AsyncMock(return_value=mock_batch_resp)) as mock_fwd:
        res = client.post("/api/clips/enrich-rich-batch", json={"clip_ids": [235, 217], "force": True})
        assert res.status_code == 200
        assert "no-store" in res.headers.get("cache-control", "")
        assert res.json()["processed_count"] == 1
        assert mock_fwd.await_count == 1


def test_portal_slim_clipboard_shortcut_and_vocab_live_sync(client):
    import re
    import subprocess

    html = client.get("/").text
    mini_start = html.index('<div id="collapsed-mini-bar"')
    mini_end = html.index('</div>', mini_start)
    mini_block = html[mini_start:mini_end]

    # Single slim 28px bar containing compact 📌 الحافظة right beside 📚 بنك المفردات
    assert "height: 28px;" in html
    assert "flex-wrap: nowrap;" in html
    assert 'id="mini-tab-clips"' in mini_block
    assert 'id="mini-clips-badge"' in mini_block
    assert "📌 الحافظة" in mini_block
    assert mini_block.index('id="mini-tab-vocab"') < mini_block.index('id="mini-tab-clips"') < mini_block.index('id="mini-tab-coach"')
    assert 'id="tab-btn-clips"' in html
    assert 'id="badge-clips"' in html
    assert "de_coach_open_clipboard_cards" in html
    assert "de_coach_open_clipboard_on_load" in html
    assert "de_coach_clipboard_mode_state" in html
    assert "refreshPortalClipsCount" in html

    vocab_html = client.get("/vocab/").text
    for tok in (
        "de_coach_open_clipboard_cards",
        "de_coach_exit_clipboard_cards",
        "de_coach_open_clipboard_on_load",
        "de_coach_clipboard_mode_state",
        "⏳ جاري التجهيز تلقائياً...",
        "syncClipAutoEnrichPolling",
        "buildClipCaseBadgeHTML",
        "pronominal_note",
        "clip-batch-audit-btn",
        "data-clip-reaudit",
        "clip-audit-report-strip",
        "hero-extra-meanings",
        "extractClipExtraMeaningsAr",
    ):
        assert tok in vocab_html

    # Verify cleanClipForTts strips '+ D' / '+ A' / '|' cleanly so TTS & MP3 never read '+ D' aloud
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", vocab_html, re.DOTALL)
    main_js = scripts[-1]
    fn_start = main_js.index("function cleanClipForTts(")
    fn_end = main_js.index("function extractClipUnifiedSynonyms(")
    fn_slice = main_js[fn_start:fn_end]
    node_code = f"""
const assert = require('assert');
{fn_slice}
assert.strictEqual(cleanClipForTts('leiden an + D'), 'leiden an');
assert.strictEqual(cleanClipForTts('sich interessieren für + A'), 'sich interessieren für');
assert.strictEqual(cleanClipForTts('an|klicken'), 'anklicken');
assert.strictEqual(cleanClipForYouglish('leiden an + D'), 'leiden an');
console.log('VOCAB_TTS_CLEAN_OK');
"""
    run = subprocess.run(["node", "-"], input=node_code, text=True, capture_output=True)
    assert run.returncode == 0, run.stderr
    assert "VOCAB_TTS_CLEAN_OK" in run.stdout


def test_eye_comfort_theme_system_assets_and_sync(client):
    """Verify 5-mode eye-comfort theme assets, slim top-bar switcher, PDF safety, and JS runtime sync."""
    import json
    import os
    import re
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    root_dir = Path(__file__).resolve().parent.parent

    res_css = client.get("/portal-theme.css")
    assert res_css.status_code == 200
    assert "no-store" in res_css.headers.get("cache-control", "")
    css_text = res_css.text

    res_js = client.get("/portal-theme.js")
    assert res_js.status_code == 200
    assert "no-store" in res_js.headers.get("cache-control", "")
    js_text = res_js.text

    # Guard: NEVER invert PDF pages, canvases, or highlight layers (strip comments before asserting)
    css_no_comments = re.sub(r"/\*.*?\*/", "", css_text, flags=re.S)
    assert "invert(" not in css_no_comments

    # All 5 required modes + Arabic labels exist
    for mode_id, ar_label in (
        ("default", "الافتراضي"),
        ("warm-paper", "ورقي دافئ"),
        ("soft-dark", "داكن ناعم"),
        ("warm-night", "ليلي دافئ"),
        ("eink", "حبر إلكتروني هادي"),
    ):
        assert f"'{mode_id}'" in js_text or f'"{mode_id}"' in js_text
        assert ar_label in js_text
        if mode_id != "default":
            assert f'html[data-portal-theme="{mode_id}"]' in css_text

    # Slim 28px portal top bar hosts the compact theme button without inflating height
    portal_html = client.get("/").text
    assert 'href="/portal-theme.css?v=v111"' in portal_html
    assert 'src="/portal-theme.js?v=v111"' in portal_html
    assert "height: 28px;" in portal_html
    assert "flex-wrap: nowrap;" in portal_html

    mini_start = portal_html.index('<div id="collapsed-mini-bar"')
    mini_end = portal_html.index("</div>", mini_start)
    mini_block = portal_html[mini_start:mini_end]
    assert 'id="mini-theme-btn"' in mini_block
    assert 'id="portal-theme-popover"' not in mini_block
    assert 'id="portal-theme-popover"' in portal_html[mini_end:]

    # All embedded German + English tab HTML templates load the shared theme stylesheet & controller
    for tab_path in (
        Path("sprechen1/app/static/index.html"),
        Path("sprechen1/app/static/sentences.html"),
        Path("sprechen1/app/static/audio_trimmer.html"),
        Path("sprechen1/app/static/reader.html"),
        Path("german_coach/app/static/index.html"),
        Path("english_vocab/app/static/index.html"),
        Path("english_coach/app/static/index.html"),
    ):
        tab_html = (root_dir / tab_path).read_text(encoding="utf-8")
        assert '/portal-theme.css?v=v111' in tab_html, f"Missing portal-theme.css in {tab_path}"
        assert '/portal-theme.js?v=v111' in tab_html, f"Missing portal-theme.js in {tab_path}"

    # Verify Sentence Memorizer 5-theme highlight & popover parity in portal-theme.css
    for tok in ("#hl-palette-popover", "#sv-word-popover", "mark.sv-hl", ".sv-word.sv-selected"):
        assert tok in css_text, f"Missing Sentence Memorizer theme token {tok} in portal-theme.css"

    # Verify standalone sub-apps also expose /portal-theme.css and /portal-theme.js via isolated FastAPI clients
    for app_dir in (root_dir / "sprechen1", root_dir / "german_coach"):
        with tempfile.TemporaryDirectory() as td:
            sub_env = {**os.environ, "DB_PATH": str(Path(td) / "test.db")}
            probe = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "from fastapi.testclient import TestClient\n"
                        "import app.config as cfg\n"
                        "from app.main import app\n"
                        "assert 'test.db' in str(cfg.DB_PATH)\n"
                        "with TestClient(app) as c:\n"
                        "    r1 = c.get('/portal-theme.css')\n"
                        "    r2 = c.get('/portal-theme.js')\n"
                        "    assert r1.status_code == 200 and 'no-store' in r1.headers.get('cache-control', '')\n"
                        "    assert r2.status_code == 200 and 'videos1_portal_theme_v1' in r2.text\n"
                        "print('SUBAPP_THEME_OK')\n"
                    ),
                ],
                cwd=str(app_dir),
                env=sub_env,
                text=True,
                capture_output=True,
            )
        assert probe.returncode == 0, f"{app_dir.name} failed:\n{probe.stdout}\n{probe.stderr}"
        assert "SUBAPP_THEME_OK" in probe.stdout

    # Node syntax check + runtime execution of portal-theme.js (localStorage persistence + postMessage sync)
    syntax_check = subprocess.run(
        ["node", "--check", str(root_dir / "static" / "portal-theme.js")],
        text=True,
        capture_output=True,
    )
    assert syntax_check.returncode == 0, syntax_check.stderr

    runtime_script = f"""
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');

const store = {{}};
const attrs = {{}};
const listeners = {{}};
const dispatched = [];

const sandbox = {{
  document: {{
    documentElement: {{
      setAttribute: (k, v) => {{ attrs[k] = String(v); }},
      getAttribute: (k) => attrs[k] || null,
    }},
  }},
  window: {{
    location: {{ origin: 'http://127.0.0.1:8095' }},
    localStorage: {{
      getItem: (k) => (Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null),
      setItem: (k, v) => {{ store[k] = String(v); }},
    }},
    addEventListener: (ev, fn) => {{ (listeners[ev] = listeners[ev] || []).push(fn); }},
    dispatchEvent: (ev) => {{ dispatched.push(ev); }},
  }},
  CustomEvent: function (name, opts) {{ this.type = name; this.detail = (opts && opts.detail) || {{}}; }},
}};
sandbox.window.window = sandbox.window;
vm.runInNewContext(fs.readFileSync({json.dumps(str(root_dir / "static" / "portal-theme.js"))}, 'utf8'), sandbox);

const api = sandbox.window.__videos1Theme;
assert.strictEqual(api.THEMES.length, 5);
assert.strictEqual(api.getTheme(), 'default');
assert.strictEqual(attrs['data-portal-theme'], 'default');

// Invalid values fall back safely
assert.strictEqual(api.applyTheme('unknown-xyz', true), 'default');

// All 5 presets persist and apply cleanly
for (const id of ['warm-paper', 'soft-dark', 'warm-night', 'eink', 'default']) {{
  api.applyTheme(id, true);
  assert.strictEqual(attrs['data-portal-theme'], id);
  assert.strictEqual(store['videos1_portal_theme_v1'], id);
}}

// Cross-origin message ignored; same-origin message applies + persists
listeners.message.forEach((fn) => fn({{ origin: 'https://evil.example', data: {{ type: 'portal-theme', theme: 'soft-dark' }} }}));
assert.strictEqual(api.getTheme(), 'default');

listeners.message.forEach((fn) => fn({{ origin: 'http://127.0.0.1:8095', data: {{ type: 'portal-theme', theme: 'warm-night' }} }}));
assert.strictEqual(api.getTheme(), 'warm-night');
assert.strictEqual(store['videos1_portal_theme_v1'], 'warm-night');

// Storage sync updates attribute immediately
listeners.storage.forEach((fn) => fn({{ key: 'videos1_portal_theme_v1', newValue: 'eink' }}));
assert.strictEqual(api.getTheme(), 'eink');

console.log('PORTAL_THEME_RUNTIME_OK');
"""
    runtime_res = subprocess.run(["node", "-"], input=runtime_script, text=True, capture_output=True)
    assert runtime_res.returncode == 0, runtime_res.stderr + runtime_res.stdout
    assert "PORTAL_THEME_RUNTIME_OK" in runtime_res.stdout


def test_portal_slim_daftr_shortcut_and_coach_card_upgrades(client):
    """Verify slim top-bar Daftr shortcut + sync, compact Coach stop icons, collapsed Panel #2, and theme CSS."""
    import re
    import subprocess
    from pathlib import Path

    root_dir = Path(__file__).resolve().parent.parent

    # 1. Slim 28px top bar hosts compact 📓 الدفتر pill with live count badge & zero wrapping
    portal_html = client.get("/").text
    mini_start = portal_html.index('<div id="collapsed-mini-bar"')
    mini_end = portal_html.index("</div>", mini_start)
    mini_block = portal_html[mini_start:mini_end]

    assert "height: 28px;" in portal_html
    assert "min-height: 28px;" in portal_html
    assert "max-height: 28px;" in portal_html
    assert "flex-wrap: nowrap;" in portal_html
    assert 'id="mini-tab-notebook"' in mini_block
    assert 'id="mini-notebook-badge"' in mini_block
    assert "📓 الدفتر" in mini_block
    assert mini_block.index('id="mini-tab-reader"') < mini_block.index('id="mini-tab-notebook"') < mini_block.index('id="mini-expand-btn"')

    assert 'id="tab-btn-notebook"' in portal_html
    assert 'id="badge-notebook"' in portal_html
    for tok in (
        "refreshPortalNotebookCount",
        "/api/reader/notebook/summary",
        "openPortalNotebookDrawer",
        "openPortalReaderDocs",
        "de_coach_open_notebook_drawer",
        "de_coach_close_notebook_drawer",
        "de_coach_open_notebook_on_load",
        "de_coach_notebook_updated",
        "de_coach_notebook_mode_state",
    ):
        assert tok in portal_html, f"Missing portal Daftr sync token: {tok}"

    # Syntax-check portal inline script
    portal_scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", portal_html, re.DOTALL)
    assert portal_scripts
    for s in portal_scripts:
        chk = subprocess.run(["node", "--check", "-"], input=s, text=True, capture_output=True)
        assert chk.returncode == 0, f"portal inline script syntax error:\n{chk.stderr}"

    # 2. Reader iframe wiring for Daftr open & live count broadcast
    reader_html = client.get("/reader/").text
    for tok in (
        "de_coach_open_notebook_drawer",
        "de_coach_close_notebook_drawer",
        "de_coach_open_notebook_on_load",
        "de_coach_notebook_updated",
        "de_coach_notebook_mode_state",
        "notifyParentNotebookUpdated",
    ):
        assert tok in reader_html, f"Missing reader Daftr token: {tok}"

    # 3. German Coach compact stop icons on left of Card 1 + default-collapsed Panel #2
    coach_html = client.get("/coach/").text
    assert 'class="input-stop-row"' not in coach_html
    assert 'id="input-stop-row"' not in coach_html

    row_start = coach_html.index('<div class="input-primary-row">')
    row_end = coach_html.index('<div id="direct-translate-card"', row_start)
    primary_row_html = coach_html[row_start:row_end]
    actions_start = primary_row_html.index('<div class="actions-group">')
    mics_block = primary_row_html[:actions_start]
    actions_block = primary_row_html[actions_start:]

    assert 'id="btn-mic-de"' in mics_block
    assert 'id="btn-mic-ar"' in mics_block
    assert 'id="btn-mic-stop"' not in mics_block
    assert 'id="btn-stop-speech"' not in mics_block

    assert 'id="btn-mic-stop"' in actions_block
    assert 'id="btn-stop-speech"' in actions_block
    assert 'btn-icon-compact btn-mic-stop' in actions_block
    assert 'btn-icon-compact btn-stop-voice' in actions_block
    assert 'id="btn-clear-input"' in actions_block
    assert 'id="btn-copy-input"' in actions_block
    assert 'id="btn-submit-correct"' in actions_block

    assert '<section id="sec-2" class="section-card sec-2 is-collapsed">' in coach_html
    assert 'id="sec2-toggle-header"' in coach_html
    assert 'aria-expanded="false"' in coach_html
    assert 'id="sec2-error-count-badge"' in coach_html
    assert 'id="sec2-collapse-chevron"' in coach_html
    assert 'id="sec2-collapsible-body"' in coach_html

    # 4. German Coach JS syntax & theme parity CSS selectors
    coach_js_chk = subprocess.run(
        ["node", "--check", str(root_dir / "german_coach" / "app" / "static" / "app.js")],
        text=True,
        capture_output=True,
    )
    assert coach_js_chk.returncode == 0, coach_js_chk.stderr

    theme_css = client.get("/portal-theme.css").text
    for theme_sel in (
        ".mini-notebook-badge",
        ".btn-mic-stop",
        ".btn-stop-voice",
        ".sec2-toggle-header",
        ".sec2-error-badge",
        ".sec2-collapse-chevron",
    ):
        assert theme_sel in theme_css, f"Missing theme parity rule in portal-theme.css: {theme_sel}"


def test_dynamic_free_port_discovery_identity_and_surgical_stop(client, tmp_path, monkeypatch):
    """Verifies foreign HTTP listeners are rejected & untouched, dynamic wiring works end-to-end, and stop is surgical."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json
    import socket
    import subprocess
    import threading
    from unittest.mock import patch

    import app.main as portal_main
    from app import runtime_ports
    from scripts import launch_app

    def _pick_consecutive_block(count: int = 6) -> int:
        # Find an unused contiguous port block in ephemeral range for deterministic collision simulation
        for base in range(47100, 49000, 10):
            if all(runtime_ports.is_port_truly_free(base + i) for i in range(count)):
                return base
        raise RuntimeError("No free contiguous test port block found")

    base_port = _pick_consecutive_block(6)
    p_foreign_404 = base_port
    p_foreign_fake_ok = base_port + 1
    p_sprechen_live = base_port + 2
    p_coach_preferred = base_port + 3
    p_portal_preferred = base_port + 4

    foreign_hits = []

    class _Foreign404Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            foreign_hits.append(("404", self.path))
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"detail":"Foreign Not Found"}')

    class _ForeignFake200Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            foreign_hits.append(("fake200", self.path))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            # Returns HTTP 200 ok WITHOUT videos1/sprechen1 service identity -> must be rejected!
            self.wfile.write(b'{"status":"ok","app":"unrelated_project"}')

    class _FakeSprechenHandler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"status": "ok", "app": "vocab_tutor", "service": "sprechen1_vocab_tutor"}).encode("utf-8"))
                return
            if self.path == "/api/reader/documents":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"items": [{"id": 99, "title": "DynamicPortTest.pdf"}]}).encode("utf-8"))
                return
            if self.path == "/api/reader/notebook/summary":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"rules_count": 2, "notes_count": 1, "total_count": 3}).encode("utf-8"))
                return
            self.send_response(404)
            self.end_headers()

    srv_404 = ThreadingHTTPServer(("127.0.0.1", p_foreign_404), _Foreign404Handler)
    srv_fake = ThreadingHTTPServer(("127.0.0.1", p_foreign_fake_ok), _ForeignFake200Handler)
    srv_sprechen = ThreadingHTTPServer(("127.0.0.1", p_sprechen_live), _FakeSprechenHandler)
    threads = [
        threading.Thread(target=srv_404.serve_forever, daemon=True),
        threading.Thread(target=srv_fake.serve_forever, daemon=True),
        threading.Thread(target=srv_sprechen.serve_forever, daemon=True),
    ]
    for t in threads:
        t.start()

    try:
        # 1. Port availability & identity verification strictly reject 404 and wrong-identity HTTP 200 servers
        assert runtime_ports.is_port_truly_free(p_foreign_404) is False
        assert runtime_ports.is_port_truly_free(p_foreign_fake_ok) is False
        assert runtime_ports.probe_service_identity("sprechen1", p_foreign_404) is False
        assert runtime_ports.probe_service_identity("sprechen1", p_foreign_fake_ok) is False
        assert runtime_ports.probe_service_identity("sprechen1", p_sprechen_live) is True

        # 2. Simulate preferred ports occupied by foreign 404 & foreign fake-200 listeners
        test_specs = {
            **runtime_ports.SERVICE_SPECS,
            "sprechen1": runtime_ports.ServiceSpec("sprechen1", "sprechen1_vocab_tutor", p_foreign_404, "127.0.0.1", "/health", "sprechen1"),
            "german_coach": runtime_ports.ServiceSpec("german_coach", "german_coach", p_coach_preferred, "127.0.0.1", "/api/health", "german_coach"),
            "videos1": runtime_ports.ServiceSpec("videos1", "videos1_portal", p_portal_preferred, "0.0.0.0", "/health", "."),
        }
        with patch.object(runtime_ports, "SERVICE_SPECS", test_specs), patch.object(
            runtime_ports, "ALL_PREFERRED_PORTS", {s.preferred_port for s in test_specs.values()}
        ):
            allocs = runtime_ports.allocate_service_ports(("german_coach", "sprechen1", "videos1"))

        # Must skip p_foreign_404 and p_foreign_fake_ok, reuse verified live sprechen1 on p_sprechen_live, and keep distinct free ports
        assert allocs["sprechen1"]["port"] == p_sprechen_live
        assert allocs["sprechen1"]["already_running"] is True
        assert allocs["german_coach"]["port"] == p_coach_preferred
        assert allocs["videos1"]["port"] == p_portal_preferred
        assert len({a["port"] for a in allocs.values()}) == 3

        # 3. Wire Portal dynamically to p_sprechen_live and verify real HTTP 200 responses through TestClient
        orig_vocab_url = portal_main.VOCAB_URL
        try:
            portal_main.VOCAB_URL = allocs["sprechen1"]["url"]
            res_docs = client.get("/api/reader/documents")
            assert res_docs.status_code == 200
            assert res_docs.json()["items"][0]["title"] == "DynamicPortTest.pdf"

            res_nb = client.get("/api/reader/notebook/summary")
            assert res_nb.status_code == 200
            assert res_nb.json()["total_count"] == 3
        finally:
            portal_main.VOCAB_URL = orig_vocab_url

        # Foreign servers remained 100% untouched & responsive
        assert runtime_ports.fetch_http_json(f"http://127.0.0.1:{p_foreign_fake_ok}/health")[0] == 200

        # 4. Surgical stop ONLY terminates verified videos1 uvicorn PIDs, never recycled/foreign PIDs
        rt_file = tmp_path / ".runtime_ports.json"
        runtime_ports.save_runtime_state(
            {
                "base_dir": str(runtime_ports.BASE_DIR),
                "services": {
                    "sprechen1": {"pid": 9001, "port": p_sprechen_live, "service_id": "sprechen1_vocab_tutor"},
                    "german_coach": {"pid": 9002, "port": p_coach_preferred, "service_id": "german_coach"},
                    "videos1": {"pid": 9003, "port": p_portal_preferred, "service_id": "videos1_portal"},
                    "recycled_foreign": {"pid": 9004, "port": p_foreign_404, "service_id": "german_coach"},
                },
            },
            rt_file,
        )
        fake_procs = {
            9001: {"pid": 9001, "command_line": r"D:\DeutschApp\deutsch_windows_bundle\videos1\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8096", "executable": ""},
            9002: {"pid": 9002, "command_line": r"D:\DeutschApp\deutsch_windows_bundle\videos1\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8085", "executable": ""},
            9003: {"pid": 9003, "command_line": r"D:\DeutschApp\deutsch_windows_bundle\videos1\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8095", "executable": ""},
            9004: {"pid": 9004, "command_line": r"C:\Python312\python.exe server.py", "executable": r"C:\Python312\python.exe"},
        }
        killed_pids = []
        stop_summary = runtime_ports.surgical_stop_services(
            base_dir=runtime_ports.BASE_DIR,
            runtime_file=rt_file,
            inspect_pids_fn=lambda pids: {p: fake_procs[p] for p in pids if p in fake_procs},
            find_port_pids_fn=lambda _ports: {p_foreign_404: [9004], p_foreign_fake_ok: [9005]},
            identity_probe_fn=lambda svc, port: port == p_sprechen_live and svc == "sprechen1",
            terminate_pid_fn=lambda pid: (killed_pids.append(pid) or True),
        )
        assert sorted(killed_pids) == [9001, 9002, 9003]
        assert 9004 not in killed_pids
        assert 9005 not in killed_pids
        assert not rt_file.exists()
        assert len(stop_summary["stopped"]) == 3

        # 5. Verify .runtime_ports.json is gitignored & launch_app build_portal_launch_url handles dynamic ports
        assert launch_app.build_portal_launch_url(p_portal_preferred) == f"http://localhost:{p_portal_preferred}/?v=v111"
        gi = subprocess.run(["git", "check-ignore", "-q", ".runtime_ports.json"], cwd=str(runtime_ports.BASE_DIR))
        assert gi.returncode == 0
    finally:
        srv_404.shutdown()
        srv_fake.shutdown()
        srv_sprechen.shutdown()
        srv_404.server_close()
        srv_fake.server_close()
        srv_sprechen.server_close()


def test_portal_reader_text_edits_proxy_and_docx_theme_isolation(client):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json as _json
    import re as _re
    import threading as _threading
    import app.main as portal_main

    observed_calls = []

    class _MockTextEditsHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _reply_json(self, code: int, body: dict):
            raw = _json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            observed_calls.append(("GET", self.path))
            self._reply_json(200, {"items": [{"id": 44, "edit_type": "replace", "new_text": "Neu"}], "total": 1})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0") or 0)
            payload = _json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            observed_calls.append(("POST", self.path, payload))
            self._reply_json(200, {"id": 44, **payload})

        def do_PATCH(self):
            n = int(self.headers.get("Content-Length", "0") or 0)
            payload = _json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            observed_calls.append(("PATCH", self.path, payload))
            self._reply_json(200, {"id": 44, "new_text": "Updated", **payload})

        def do_DELETE(self):
            observed_calls.append(("DELETE", self.path))
            self._reply_json(200, {"deleted": True, "id": 44})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockTextEditsHandler)
    port = srv.server_address[1]
    t = _threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    orig_vocab_url = portal_main.VOCAB_URL
    try:
        portal_main.VOCAB_URL = f"http://127.0.0.1:{port}"
        for prefix in ("/api/reader", "/vocab/api/reader"):
            g = client.get(f"{prefix}/documents/9/text-edits")
            assert g.status_code == 200 and g.json()["total"] == 1
            assert "no-store" in (g.headers.get("cache-control") or "").lower()

            p = client.post(
                f"{prefix}/documents/9/text-edits",
                json={"page_num": 1, "edit_type": "add", "x_norm": 0.2, "y_norm": 0.3, "w_norm": 0.3, "h_norm": 0.05, "new_text": "Hallo"},
            )
            assert p.status_code == 200 and p.json()["id"] == 44
            assert "no-store" in (p.headers.get("cache-control") or "").lower()

            u = client.patch(f"{prefix}/text-edits/44", json={"font_size": 20})
            assert u.status_code == 200 and u.json()["font_size"] == 20
            assert "no-store" in (u.headers.get("cache-control") or "").lower()

            d = client.delete(f"{prefix}/text-edits/44")
            assert d.status_code == 200 and d.json()["deleted"] is True
            assert "no-store" in (d.headers.get("cache-control") or "").lower()

        assert len(observed_calls) == 8
    finally:
        portal_main.VOCAB_URL = orig_vocab_url
        srv.shutdown()
        srv.server_close()

    # Verify portal-theme.css protects .docx-paper custom styles and keeps NO invert()
    css = (portal_main.BASE_DIR / "static" / "portal-theme.css").read_text(encoding="utf-8")
    assert "invert(" not in _re.sub(r"/\*.*?\*/", "", css, flags=_re.S)
    assert ":not(.docx-paper *)" in css
    assert ":not(.text-edit-item *)" in css


def test_portal_reader_context_alternatives_proxy_and_429_forwarding(client):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json as _json
    import threading as _threading
    import app.main as portal_main

    observed_calls = []

    class _MockAltHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _reply_json(self, code, data, extra_headers=None):
            raw = _json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0") or 0)
            payload = _json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            observed_calls.append((self.path, payload))
            if payload.get("target_text") == "rate_limit_case":
                self._reply_json(429, {"detail": "HTTP 429 rate limit"}, {"Retry-After": "9"})
                return
            self._reply_json(
                200,
                {
                    "target_text": payload.get("target_text", ""),
                    "sentence_text": payload.get("sentence_text", ""),
                    "mode": "word",
                    "pos": "verb",
                    "items": [
                        {
                            "replacement": "fortzuwerfen",
                            "lemma": "fortwerfen",
                            "meaning_ar": "أن يلقي بعيداً",
                            "note_ar": "B2 طبيعي",
                            "gender_change": False,
                            "phrase_override": None,
                        }
                    ],
                    "provider": "groq",
                    "model": "openai/gpt-oss-120b",
                    "cached": True,
                },
            )

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockAltHandler)
    port = srv.server_address[1]
    t = _threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    orig_vocab_url = portal_main.VOCAB_URL
    try:
        portal_main.VOCAB_URL = f"http://127.0.0.1:{port}"
        for prefix in ("/api/reader", "/vocab/api/reader"):
            ok = client.post(
                f"{prefix}/context-alternatives",
                json={"target_text": "wegzuwerfen", "sentence_text": "Statt es wegzuwerfen."},
            )
            assert ok.status_code == 200
            assert "no-store" in (ok.headers.get("cache-control") or "").lower()
            assert ok.json()["items"][0]["replacement"] == "fortzuwerfen"

            lim = client.post(
                f"{prefix}/context-alternatives",
                json={"target_text": "rate_limit_case", "sentence_text": "Test."},
            )
            assert lim.status_code == 429
            assert "no-store" in (lim.headers.get("cache-control") or "").lower()
            assert lim.headers.get("retry-after") == "9"

        assert [p for p, _ in observed_calls] == [
            "/api/reader/context-alternatives",
            "/api/reader/context-alternatives",
            "/api/reader/context-alternatives",
            "/api/reader/context-alternatives",
        ]
    finally:
        portal_main.VOCAB_URL = orig_vocab_url
        srv.shutdown()
        srv.server_close()


def test_portal_zoom_ceiling_raised_above_150_and_js_syntax(client):
    import re as _re
    import subprocess as _sub
    from pathlib import Path as _Path

    portal_html = client.get("/").text
    assert "PORTAL_MAX_ZOOM_PCT = 220" in portal_html
    assert "Math.min(PORTAL_MAX_ZOOM_PCT" in portal_html
    assert "Math.min(150," not in portal_html

    # Keep slim 28px single-row mini bar unchanged
    mini_css = portal_html[portal_html.index("#collapsed-mini-bar {") : portal_html.index(".mini-pill-btn {")]
    assert "height: 28px;" in mini_css
    assert "flex-wrap: nowrap;" in mini_css

    # Validate syntax of portal script and german_coach/app.js
    scripts = _re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", portal_html, _re.DOTALL)
    assert scripts
    for idx, s in enumerate(scripts):
        chk = _sub.run(["node", "--check", "-"], input=s, text=True, capture_output=True)
        assert chk.returncode == 0, f"portal script #{idx} syntax error:\n{chk.stderr}"

    coach_js_path = _Path(__file__).resolve().parents[1] / "german_coach" / "app" / "static" / "app.js"
    chk_coach = _sub.run(["node", "--check", str(coach_js_path)], text=True, capture_output=True)
    assert chk_coach.returncode == 0, f"coach app.js syntax error:\n{chk_coach.stderr}"
    coach_js_txt = coach_js_path.read_text(encoding="utf-8")
    assert "Math.min(220," in coach_js_txt

    # Verify in Node that Portal zoom reaches 220% and propagates via postMessage
    main_js = scripts[-1]
    zoom_block = main_js[
        main_js.index("const ZOOM_KEY = 'videos1_zoom_pct_v1';")
        : main_js.index("function sendThemeToFrame(")
    ]
    apply_start = main_js.index("function applyPortalZoom(")
    apply_end = main_js.index("[frameDeVocab, frameDeCoach, frameDeSentences, frameDeAudioTrimmer, frameDeReader, frameEnVocab, frameEnCoach].forEach((f) => {", apply_start)
    apply_block = main_js[apply_start:apply_end]
    harness = f"""
const assert = require('assert');
const posted = [];
const storage = {{}};
const localStorage = {{
  getItem: (k) => (k in storage ? storage[k] : null),
  setItem: (k, v) => {{ storage[k] = String(v); }},
}};
const window = {{ location: {{ origin: 'http://127.0.0.1:8095' }} }};
const miniZoomOutStub = {{}}, miniZoomInStub = {{}}, miniZoomResetStub = {{ textContent: '100%' }};
const miniFullscreenStub = {{}}, miniThemeStub = {{}}, themePopoverStub = {{}}, themeOptionsStub = {{}};
function mkFrame(name) {{
  return {{ contentWindow: {{ postMessage: (msg, origin) => posted.push({{ name, msg, origin }}) }} }};
}}
const frameDeVocab = mkFrame('vocab'), frameDeCoach = mkFrame('coach'), frameDeSentences = mkFrame('sentences');
const frameDeAudioTrimmer = mkFrame('trimmer'), frameDeReader = mkFrame('reader'), frameEnVocab = mkFrame('en_vocab'), frameEnCoach = mkFrame('en_coach');
const document = {{
  getElementById: (id) => ({{ 'mini-zoom-out': miniZoomOutStub, 'mini-zoom-reset': miniZoomResetStub, 'mini-zoom-in': miniZoomInStub, 'mini-fullscreen-btn': miniFullscreenStub, 'mini-theme-btn': miniThemeStub, 'portal-theme-popover': themePopoverStub, 'portal-theme-options': themeOptionsStub }})[id] || null,
}};
{zoom_block}
{apply_block}
applyPortalZoom(180);
assert.strictEqual(currentZoomPct, 180);
assert.strictEqual(miniZoomReset.textContent, '180%');
applyPortalZoom(260);
assert.strictEqual(currentZoomPct, 220);
assert.strictEqual(miniZoomReset.textContent, '220%');
assert.strictEqual(storage['videos1_zoom_pct_v1'], '220');
const readerPosts = posted.filter((p) => p.name === 'reader').map((p) => p.msg.zoomPct);
assert.deepStrictEqual(readerPosts, [180, 220]);
applyPortalZoom(50);
assert.strictEqual(currentZoomPct, 70);
console.log('PORTAL_ZOOM_220_OK');
"""
    run_res = _sub.run(["node", "-e", harness], text=True, capture_output=True)
    assert run_res.returncode == 0, f"Portal zoom harness failed:\n{run_res.stderr}\n{run_res.stdout}"
    assert "PORTAL_ZOOM_220_OK" in run_res.stdout


def test_portal_reader_b2_expander_proxy_and_429_forwarding(client):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json as _json
    import threading as _threading
    import app.main as portal_main

    observed_calls = []

    class _MockB2Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _reply_json(self, code, data, extra_headers=None):
            raw = _json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            ln = int(self.headers.get("Content-Length") or 0)
            body = _json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            observed_calls.append((self.path, body))
            if self.path == "/api/reader/b2-expand":
                if "rate_limit_case" in str(body.get("selected_text") or ""):
                    return self._reply_json(429, {"detail": "Rate limit (429)"}, {"Retry-After": "14"})
                return self._reply_json(
                    200,
                    {
                        "cache_key": "v1::abc",
                        "topic_title": body.get("topic_title", ""),
                        "option_title": body.get("option_title", ""),
                        "selected_text": body.get("selected_text", ""),
                        "sections": {"clarification": [{"id": "c1", "de": "Test.", "ar": "اختبار"}]},
                        "provider": "groq",
                        "cached": False,
                    },
                )
            if self.path == "/api/reader/b2-expand/more":
                return self._reply_json(
                    200,
                    {
                        "section": body.get("section"),
                        "new_items": [{"id": "c2", "de": "Neu.", "ar": "جديد"}],
                        "cache_updated": True,
                    },
                )
            if self.path == "/api/reader/b2-expand/update-item":
                return self._reply_json(200, {"updated": True})
            return self._reply_json(404, {"detail": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockB2Handler)
    port = srv.server_address[1]
    t = _threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    orig_vocab_url = portal_main.VOCAB_URL
    portal_main.VOCAB_URL = f"http://127.0.0.1:{port}"
    try:
        for prefix in ("/api/reader", "/vocab/api/reader"):
            ok_exp = client.post(
                f"{prefix}/b2-expand",
                json={"selected_text": "Papier sparen", "topic_title": "1. Umweltschutz", "option_title": "4) Papier sparen"},
            )
            assert ok_exp.status_code == 200
            assert "no-store" in (ok_exp.headers.get("cache-control") or "").lower()
            assert ok_exp.json()["sections"]["clarification"][0]["de"] == "Test."

            ok_more = client.post(
                f"{prefix}/b2-expand/more",
                json={
                    "selected_text": "Papier sparen",
                    "section": "clarification",
                    "exclude_sentences": ["Test."],
                },
            )
            assert ok_more.status_code == 200
            assert "no-store" in (ok_more.headers.get("cache-control") or "").lower()
            assert ok_more.json()["cache_updated"] is True

            ok_upd = client.post(
                f"{prefix}/b2-expand/update-item",
                json={
                    "selected_text": "Papier sparen",
                    "section": "clarification",
                    "item_index": 0,
                    "new_text": "Aktualisiert.",
                },
            )
            assert ok_upd.status_code == 200
            assert "no-store" in (ok_upd.headers.get("cache-control") or "").lower()
            assert ok_upd.json()["updated"] is True

            lim = client.post(
                f"{prefix}/b2-expand",
                json={"selected_text": "rate_limit_case"},
            )
            assert lim.status_code == 429
            assert "no-store" in (lim.headers.get("cache-control") or "").lower()
            assert lim.headers.get("retry-after") == "14"

        assert [p for p, _ in observed_calls] == [
            "/api/reader/b2-expand",
            "/api/reader/b2-expand/more",
            "/api/reader/b2-expand/update-item",
            "/api/reader/b2-expand",
            "/api/reader/b2-expand",
            "/api/reader/b2-expand/more",
            "/api/reader/b2-expand/update-item",
            "/api/reader/b2-expand",
        ]
    finally:
        portal_main.VOCAB_URL = orig_vocab_url
        srv.shutdown()
        srv.server_close()


def test_portal_reader_b2_starters_and_improvise_proxy_no_store_and_429(client):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json as _json
    import threading as _threading
    import app.main as portal_main

    observed_calls = []

    class _MockB2UpgradeHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _reply_json(self, code, data, extra_headers=None):
            raw = _json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            observed_calls.append(("GET", self.path, None))
            if self.path.startswith("/api/reader/b2-starters"):
                return self._reply_json(
                    200,
                    {"items": [{"id": 1, "section": "advantages", "starter_text": "Ein großer Vorteil ist, dass ...", "is_active": True}], "active_by_section": {"advantages": "Ein großer Vorteil ist, dass ..."}, "total": 1},
                )
            if self.path.startswith("/api/reader/b2-improvise/history"):
                return self._reply_json(200, {"items": [], "total": 0})
            return self._reply_json(404, {"detail": "not found"})

        def do_POST(self):
            ln = int(self.headers.get("Content-Length") or 0)
            body = _json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            observed_calls.append(("POST", self.path, body))
            if self.path == "/api/reader/b2-starters/check":
                return self._reply_json(200, {"section": body.get("section"), "is_valid": False, "suggestions": ["Ein großer Vorteil ist, dass ..."]})
            if self.path == "/api/reader/b2-starters":
                return self._reply_json(200, {"id": 1, "section": body.get("section"), "starter_text": body.get("starter_text"), "is_active": True})
            if self.path == "/api/reader/b2-starters/clear-active":
                return self._reply_json(200, {"section": body.get("section"), "active_starter": ""})
            if self.path == "/api/reader/b2-improvise":
                if "rate_limit_proxy" in str(body.get("user_input") or ""):
                    return self._reply_json(429, {"detail": "Rate limit (429)"}, {"Retry-After": "16"})
                return self._reply_json(
                    200,
                    {
                        "id": 7,
                        "section": body.get("section"),
                        "evaluation": {"verdict": "minor_fixes", "corrected_user_de": "Test."},
                        "b2_standard": {"id": "s1", "de": "Test, sodass es klappt.", "ar": "اختبار"},
                        "b2_stronger": {"id": "s2", "de": "Test stärker.", "ar": "أقوى"},
                    },
                )
            return self._reply_json(404, {"detail": "not found"})

        def do_PATCH(self):
            ln = int(self.headers.get("Content-Length") or 0)
            body = _json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            observed_calls.append(("PATCH", self.path, body))
            return self._reply_json(200, {"id": 1, "is_active": True})

        def do_DELETE(self):
            observed_calls.append(("DELETE", self.path, None))
            return self._reply_json(200, {"deleted": True, "id": 1})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockB2UpgradeHandler)
    port = srv.server_address[1]
    t = _threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    orig_vocab_url = portal_main.VOCAB_URL
    portal_main.VOCAB_URL = f"http://127.0.0.1:{port}"
    try:
        for prefix in ("/api/reader", "/vocab/api/reader"):
            g = client.get(f"{prefix}/b2-starters")
            assert g.status_code == 200
            assert "no-store" in (g.headers.get("cache-control") or "").lower()

            chk = client.post(f"{prefix}/b2-starters/check", json={"section": "advantages", "starter_text": "Die Vorteile ist"})
            assert chk.status_code == 200
            assert "no-store" in (chk.headers.get("cache-control") or "").lower()

            cr = client.post(f"{prefix}/b2-starters", json={"section": "advantages", "starter_text": "Ein großer Vorteil ist, dass ..."})
            assert cr.status_code == 200
            assert "no-store" in (cr.headers.get("cache-control") or "").lower()

            pa = client.patch(f"{prefix}/b2-starters/1", json={"is_active": True})
            assert pa.status_code == 200
            assert "no-store" in (pa.headers.get("cache-control") or "").lower()

            imp = client.post(
                f"{prefix}/b2-improvise",
                json={"user_input": "Man spart Zeit.", "input_lang": "de", "section": "advantages", "active_starter": "Ein großer Vorteil ist, dass ..."},
            )
            assert imp.status_code == 200
            assert "no-store" in (imp.headers.get("cache-control") or "").lower()
            assert imp.json()["b2_standard"]["de"].startswith("Test")

            rl = client.post(f"{prefix}/b2-improvise", json={"user_input": "rate_limit_proxy", "input_lang": "de"})
            assert rl.status_code == 429
            assert "no-store" in (rl.headers.get("cache-control") or "").lower()
            assert rl.headers.get("retry-after") == "16"

            de = client.delete(f"{prefix}/b2-starters/1")
            assert de.status_code == 200
            assert "no-store" in (de.headers.get("cache-control") or "").lower()

        assert len(observed_calls) == 14
    finally:
        portal_main.VOCAB_URL = orig_vocab_url
        srv.shutdown()
        srv.server_close()







