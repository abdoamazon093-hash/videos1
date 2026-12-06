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
    assert "Vocab Tutor (v47)" in response.text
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
    assert "(v56)" in response.text
    assert "mic-heard-pill" in response.text
    fav = client.get("/favicon.ico")
    assert fav.status_code == 200
    assert "svg" in fav.headers.get("content-type", "")
    assert "mode-tab-de-ar" in response.text
    assert "mode-tab-ar-de" in response.text
    assert "input-primary-row" in response.text
    assert "input-stop-row" in response.text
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

