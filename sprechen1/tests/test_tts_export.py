import asyncio
import os
import subprocess
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("DB_PATH", str(Path(tempfile.gettempdir()) / "test_vocab_tutor_isolated.db"))
os.environ.setdefault("COACH_URL", "http://127.0.0.1:9")

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import fast_media, tts_export
from app.services.audio_trimmer import _find_ffmpeg_exe, probe_duration_sec


def _make_synthetic_mp3(dest_path: Path, freq_hz: int = 440, duration_sec: float = 0.3) -> None:
    ffmpeg_exe = _find_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={freq_hz}:sample_rate=24000",
        "-t",
        f"{duration_sec:.3f}",
        "-ar",
        "24000",
        "-ac",
        "1",
        "-b:a",
        "48k",
        "-c:a",
        "libmp3lame",
        str(dest_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert res.returncode == 0, f"ffmpeg synthetic tone failed: {res.stderr}"


@pytest.fixture
def isolated_tts_env(tmp_path, monkeypatch):
    cache_dir = tmp_path / "tts_cache"
    export_dir = tmp_path / "exports"
    cache_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(fast_media, "TTS_CACHE_DIR", cache_dir)
    monkeypatch.setenv("TTS_EXPORT_DIR", str(export_dir))
    tts_export._JOBS.clear()
    yield cache_dir, export_dir
    for jid in list(tts_export._JOBS.keys()):
        job = tts_export._JOBS.pop(jid, None)
        if job and job.task and not job.task.done():
            job.task.cancel()


def _poll_until_done(client: TestClient, job_id: str, timeout_sec: float = 15.0):
    deadline = time.monotonic() + timeout_sec
    last_data = None
    while time.monotonic() < deadline:
        res = client.get(f"/api/tts/export-mp3/{job_id}/status")
        assert res.status_code == 200
        assert "no-store" in res.headers.get("cache-control", "")
        last_data = res.json()
        if last_data["status"] != "running":
            return last_data
        time.sleep(0.05)
    raise AssertionError(f"Export job {job_id} did not finish in time; last={last_data}")


def test_tts_export_mp3_full_pipeline_duration_cache_arabic_and_example(isolated_tts_env, tmp_path):
    tone_clip = tmp_path / "tone_300ms.mp3"
    _make_synthetic_mp3(tone_clip, freq_hz=440, duration_sec=0.3)
    tone_bytes = tone_clip.read_bytes()

    comm_calls = []

    class FakeCommunicate:
        def __init__(self, text, voice=None, rate=None):
            self.text = text
            self.voice = voice
            self.rate = rate
            comm_calls.append((text, voice, rate))

        async def save(self, out_path: str):
            await asyncio.sleep(0.01)
            Path(out_path).write_bytes(tone_bytes)

    with patch("app.services.tts_export.edge_tts.Communicate", FakeCommunicate):
        with TestClient(app) as client:
            # 1. Exact pattern test: 2 words, repeat=3, silence=1.5s, NO arabic/example -> 2 * 3 * (0.3 + 1.5) = 10.8s
            res_start = client.post(
                "/api/tts/export-mp3",
                json={
                    "items": [
                        {"word": "das Tal", "arabic": "الوادي", "example_de": "Das Tal ist grün."},
                        {"word": "der Berg", "arabic": "الجبل", "example_de": "Der Berg ist hoch."},
                    ],
                    "repeat_count": 3,
                    "silence_seconds": 1.5,
                    "include_arabic": False,
                    "include_example": False,
                    "rate": 1.0,
                    "filename_label": "vocab_1_to_2",
                },
            )
            assert res_start.status_code == 200
            assert "no-store" in res_start.headers.get("cache-control", "")
            start_data = res_start.json()
            assert start_data["status"] == "running"
            assert start_data["total"] == 2
            job_id = start_data["job_id"]

            st = _poll_until_done(client, job_id)
            assert st["status"] == "done", f"Unexpected job status: {st}"
            assert st["completed"] == 2
            assert st["total"] == 2
            assert st["download_url"] == f"/api/tts/export-mp3/{job_id}/download"
            assert st["file_size_bytes"] > 1000
            assert len(comm_calls) == 2
            assert all(voice == "de-DE-KatjaNeural" and rate == "+0%" for _, voice, rate in comm_calls)

            dl = client.get(st["download_url"])
            assert dl.status_code == 200
            assert "audio/mpeg" in dl.headers.get("content-type", "")
            assert "attachment" in dl.headers.get("content-disposition", "")
            assert "vocab_1_to_2.mp3" in dl.headers.get("content-disposition", "")
            assert "no-store" in dl.headers.get("cache-control", "")
            assert len(dl.content) == st["file_size_bytes"]

            out_check = tmp_path / "downloaded.mp3"
            out_check.write_bytes(dl.content)
            dur = probe_duration_sec(out_check)
            assert 10.2 <= dur <= 11.5, f"Expected ~10.8s output MP3 duration, got {dur:.3f}s"

            # 2. Second run with same words at rate=1.0 MUST reuse tts_cache (0 new Edge TTS calls)
            prev_calls = len(comm_calls)
            res_cached = client.post(
                "/vocab/api/tts/export-mp3",
                json={
                    "items": [{"word": "das Tal"}, {"word": "der Berg"}],
                    "repeat_count": 1,
                    "silence_seconds": 1.0,
                    "rate": 1.0,
                },
            )
            assert res_cached.status_code == 200
            st_cached = _poll_until_done(client, res_cached.json()["job_id"])
            assert st_cached["status"] == "done"
            assert len(comm_calls) == prev_calls

            # 3. Arabic ("before") + Example + custom speed (0.85 -> -15%)
            comm_calls.clear()
            res_full = client.post(
                "/api/tts/export-mp3",
                json={
                    "items": [
                        {"word": "her/richten", "arabic": "يجهز (ويصلح)", "example_de": "Ich richte, wenn es nötig ist, alles her."}
                    ],
                    "repeat_count": 2,
                    "silence_seconds": 1.0,
                    "include_arabic": True,
                    "arabic_position": "before",
                    "include_example": True,
                    "rate": 0.85,
                },
            )
            assert res_full.status_code == 200
            st_full = _poll_until_done(client, res_full.json()["job_id"])
            assert st_full["status"] == "done"
            assert len(comm_calls) == 3
            assert ("herrichten", "de-DE-KatjaNeural", "-15%") in comm_calls
            assert ("يجهز", "ar-EG-SalmaNeural", "-15%") in comm_calls
            assert ("Ich richte, wenn es nötig ist, alles her.", "de-DE-KatjaNeural", "-15%") in comm_calls

            dl_full = client.get(st_full["download_url"])
            assert dl_full.status_code == 200
            out_full = tmp_path / "full.mp3"
            out_full.write_bytes(dl_full.content)
            dur_full = probe_duration_sec(out_full)
            # ar(0.3)+1.0 + word(0.3)+1.0 + word(0.3)+1.0 + ex(0.3)+1.0 = 5.2s
            assert 4.7 <= dur_full <= 5.8, f"Expected ~5.2s with AR+EX, got {dur_full:.3f}s"


def test_tts_export_mp3_cancel_validation_and_missing_ffmpeg(isolated_tts_env, tmp_path):
    tone_clip = tmp_path / "tone.mp3"
    _make_synthetic_mp3(tone_clip, duration_sec=0.25)
    tone_bytes = tone_clip.read_bytes()
    gate = asyncio.Event()

    class SlowFakeCommunicate:
        def __init__(self, text, voice=None, rate=None):
            self.text = text

        async def save(self, out_path: str):
            await asyncio.sleep(0.25)
            Path(out_path).write_bytes(tone_bytes)

    with patch("app.services.tts_export.edge_tts.Communicate", SlowFakeCommunicate):
        with TestClient(app) as client:
            # Validation: empty items & >200 items & empty word
            assert client.post("/api/tts/export-mp3", json={"items": []}).status_code == 422
            assert client.post("/api/tts/export-mp3", json={"items": [{"word": "   "}]}).status_code == 422
            assert client.post("/api/tts/export-mp3", json={"items": [{"word": "Wort"}] * 201}).status_code == 422
            assert client.post("/api/tts/export-mp3", json={"items": [{"word": "Wort"}], "rate": "bad"}).status_code == 400

            # Cancel flow
            res = client.post(
                "/api/tts/export-mp3",
                json={"items": [{"word": f"Wort_{i}"} for i in range(6)], "repeat_count": 2, "silence_seconds": 1.0},
            )
            assert res.status_code == 200
            jid = res.json()["job_id"]
            job_dir = tts_export.get_export_mp3_job(jid).job_dir

            c_res = client.post(f"/api/tts/export-mp3/{jid}/cancel")
            assert c_res.status_code == 200
            assert "no-store" in c_res.headers.get("cache-control", "")
            assert c_res.json()["status"] == "cancelled"

            st_after = client.get(f"/api/tts/export-mp3/{jid}/status")
            assert st_after.status_code == 200
            assert st_after.json()["status"] == "cancelled"
            assert client.get(f"/api/tts/export-mp3/{jid}/download").status_code == 409
            time.sleep(0.05)
            assert not job_dir.exists()

    # Missing ffmpeg returns clear Arabic error
    with patch("app.services.tts_export._find_ffmpeg_exe", side_effect=RuntimeError("لم يتم العثور على أداة FFmpeg على النظام.")):
        with TestClient(app) as client:
            err_res = client.post("/api/tts/export-mp3", json={"items": [{"word": "das Tal"}]})
            assert err_res.status_code == 503
            assert "FFmpeg" in err_res.json()["detail"]


def test_vocab_tutor_mp3_exporter_ui_on_doc_and_clipboard(tmp_path):
    index_path = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"
    html_text = index_path.read_text(encoding="utf-8")

    # 1. Verify HTML & JS markers
    for marker in (
        'id="mp3-export-toggle-btn"',
        'id="mp3-export-modal"',
        'id="mp3-mode-range-btn"',
        'id="mp3-mode-manual-btn"',
        'id="mp3-range-from"',
        'id="mp3-range-to"',
        'data-mp3-quick-range="20"',
        'data-mp3-quick-range="30"',
        'data-mp3-quick-range="50"',
        'data-mp3-quick-range="100"',
        'data-mp3-repeat="3"',
        'data-mp3-silence="20"',
        'id="mp3-include-arabic"',
        'id="mp3-arabic-position"',
        'id="mp3-include-example"',
        'id="mp3-pattern-preview"',
        'id="mp3-cancel-export-btn"',
        'id="mp3-download-again-link"',
        '/vocab/api/tts/export-mp3',
        'data-mp3-select-id',
        'data-mp3-range-from',
        'data-mp3-range-to',
    ):
        assert marker in html_text, f"Missing marker: {marker}"

    # 2. Extract script, verify node --check, and exercise DOM behavior across doc + clipboard cards
    import re as _re
    scripts = _re.findall(r"<script>([\s\S]*?)</script>", html_text, flags=_re.I)
    assert scripts
    js_file = tmp_path / "vocab_check.js"
    js_file.write_text(scripts[-1], encoding="utf-8")
    chk = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
    assert chk.returncode == 0, f"node --check failed:\n{chk.stderr}"

    harness_path = tmp_path / "mp3_exporter_e2e.js"
    harness_js = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const htmlText = fs.readFileSync(process.argv[2], 'utf8');
const scripts = [...htmlText.matchAll(/<script>([\s\S]*?)<\/script>/gi)];
const appScript = scripts[scripts.length - 1][1];

const mockDocWords = Array.from({ length: 25 }, (_, i) => ({
  id: i + 1,
  document_id: 1,
  page: 1,
  page_word_num: i + 1,
  word: i === 0 ? 'das Tal' : `ZebraWort_${String(i + 1).padStart(2, '0')}`,
  spokenWord: i === 0 ? 'das Tal' : `ZebraWort_${String(i + 1).padStart(2, '0')}`,
  youglishQuery: i === 0 ? 'Tal' : `ZebraWort_${String(i + 1).padStart(2, '0')}`,
  arabic: i === 0 ? 'الوادي' : `معنى_${i + 1}`,
  synonym: '',
  synonymList: [],
  is_verb: false,
  perfekt: '',
  praeteritum: '',
  grammatical_case: 'none',
  is_learned: false,
  is_review: false,
  is_special: false,
  examples: [{ de: `Beispiel ${i + 1}.`, ar: `مثال ${i + 1}` }],
  usage_meta: {
    usage_schema_version: 7,
    frequency: 'daily',
    context: 'street',
    headword_usage_pct: 90,
    spoken_note: 'طبيعي',
    headword_pos: 'noun',
    quick_example: `Das ist ZebraWort_${String(i + 1).padStart(2, '0')}.`,
    quick_example_ar: `هذا مثال ${i + 1}`,
    street_mode: 'original_is_natural'
  }
}));

const mockClips = Array.from({ length: 121 }, (_, idx) => {
  const cid = 121 - idx;
  return {
    id: cid,
    text: cid === 121 ? 'der Schatten' : `ClipWort_${cid}`,
    arabic_meaning: cid === 121 ? 'الظل' : `معنى_حافظة_${cid}`,
    label: 'من القاموس',
    examples: [{ de: `Clip Beispiel ${cid}.`, ar: `مثال ${cid}` }],
    synonyms: [],
    is_special: cid <= 30,
    usage_meta: null,
    preposition_meta: null,
  };
});

const fetchCalls = [];
let jobPollCount = 0;

class FakeClassList {
  constructor(el) { this.el = el; this.set = new Set(); }
  _sync() { this.el._className = Array.from(this.set).join(' '); }
  add(...names) { names.forEach(n => n && this.set.add(n)); this._sync(); }
  remove(...names) { names.forEach(n => this.set.delete(n)); this._sync(); }
  toggle(name, force) {
    if (force === true) { this.set.add(name); this._sync(); return true; }
    if (force === false) { this.set.delete(name); this._sync(); return false; }
    if (this.set.has(name)) { this.set.delete(name); this._sync(); return false; }
    this.set.add(name); this._sync(); return true;
  }
  contains(name) { return this.set.has(name); }
  setFromString(s) {
    this.set = new Set(String(s || '').split(/\s+/).filter(Boolean));
    this._sync();
  }
}

class FakeElement {
  constructor(tagName, id = '') {
    this.tagName = String(tagName || 'DIV').toUpperCase();
    this.nodeType = 1;
    this.id = id;
    this.attrs = {};
    if (id) this.attrs.id = id;
    this._className = '';
    this.classList = new FakeClassList(this);
    this.children = [];
    this.parentElement = null;
    this.listeners = {};
    this._innerHTML = '';
    this._textContent = '';
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.style = {};
    this.options = [];
  }
  set className(val) { this.classList.setFromString(val); this.attrs.class = this._className; }
  get className() { return this._className; }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
    if (k === 'id') this.id = String(v);
    if (k === 'class') this.className = String(v);
    if (k === 'value') this.value = String(v);
  }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  appendChild(ch) {
    if (ch && ch.tagName === 'FRAGMENT') {
      for (const c of [...ch.children]) this.appendChild(c);
      return ch;
    }
    ch.parentElement = this;
    this.children.push(ch);
    return ch;
  }
  remove() {
    if (this.parentElement) {
      this.parentElement.children = this.parentElement.children.filter(c => c !== this);
      this.parentElement = null;
    }
  }
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
  dispatchEvent(ev) {
    ev.target = ev.target || this;
    ev.currentTarget = this;
    if (!ev.preventDefault) ev.preventDefault = () => {};
    if (!ev.stopPropagation) ev.stopPropagation = () => {};
    let cur = this;
    while (cur) {
      for (const fn of (cur.listeners[ev.type] || [])) fn.call(cur, ev);
      cur = cur.parentElement;
    }
  }
  click(extra = {}) {
    if (typeof this.onclick === 'function') this.onclick({ target: this, preventDefault(){}, stopPropagation(){}, ...extra });
    this.dispatchEvent({ type: 'click', target: this, preventDefault(){}, stopPropagation(){}, ...extra });
  }
  focus() {}
  scrollIntoView() {}
  getBoundingClientRect() { return { top: 100, bottom: 200, left: 0, right: 300, width: 300, height: 100 }; }
  closest(sel) {
    const parts = sel.split(',').map(s => s.trim()).filter(Boolean);
    let cur = this;
    while (cur) {
      for (const p of parts) if (matchesSingle(cur, p)) return cur;
      cur = cur.parentElement;
    }
    return null;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  querySelectorAll(sel) {
    const parts = sel.split(',').map(s => s.trim()).filter(Boolean);
    const out = [];
    const walk = (n) => {
      for (const c of n.children) {
        if (parts.some(p => matchesDesc(c, p))) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
  set innerHTML(val) {
    this._innerHTML = String(val || '');
    this.children = [];
    parseSimpleHTMLInto(this, this._innerHTML);
  }
  get innerHTML() { return this._innerHTML; }
  set textContent(val) { this._textContent = String(val ?? ''); this._innerHTML = this._textContent; this.children = []; }
  get textContent() {
    if (this.children.length === 0) return this._textContent || this._innerHTML.replace(/<[^>]+>/g, '');
    return this.children.map(c => c.textContent).join('');
  }
}

function matchesSingle(el, sel) {
  if (!el || el.nodeType !== 1) return false;
  let s = sel.trim();
  const attrMatches = [];
  s = s.replace(/\[([^\]=]+)(?:="([^"]*)")?\]/g, (_, k, v) => {
    attrMatches.push([k.trim(), v]);
    return '';
  });
  let id = '';
  const classes = [];
  s = s.replace(/#([a-zA-Z0-9_-]+)/g, (_, i) => { id = i; return ''; });
  s = s.replace(/\.([a-zA-Z0-9_-]+)/g, (_, c) => { classes.push(c); return ''; });
  const tag = s.trim().toUpperCase();
  if (tag && el.tagName !== tag) return false;
  if (id && el.id !== id) return false;
  for (const c of classes) if (!el.classList.contains(c)) return false;
  for (const [k, v] of attrMatches) {
    const actual = el.getAttribute(k);
    if (actual === null) return false;
    if (v !== undefined && actual !== v) return false;
  }
  return true;
}

function matchesDesc(el, sel) {
  const segs = sel.trim().split(/\s*>\s*/);
  if (segs.length === 2) {
    return matchesSingle(el, segs[1]) && el.parentElement && matchesSingle(el.parentElement, segs[0]);
  }
  return matchesSingle(el, sel);
}

function parseSimpleHTMLInto(parent, html) {
  const stack = [parent];
  const tokenRe = /<(\/?)([a-zA-Z0-9]+)([^>]*)>|([^<]+)/g;
  const voidTags = new Set(['INPUT', 'BR', 'HR', 'IMG']);
  let m;
  while ((m = tokenRe.exec(html)) !== null) {
    if (m[4]) {
      const top = stack[stack.length - 1];
      top._textContent = (top._textContent || '') + m[4];
      continue;
    }
    const isClose = m[1] === '/';
    const tag = m[2].toUpperCase();
    const attrStr = m[3] || '';
    if (isClose) {
      for (let i = stack.length - 1; i > 0; i--) {
        if (stack[i].tagName === tag) { stack.length = i; break; }
      }
      continue;
    }
    const el = new FakeElement(tag);
    const attrRe = /([a-zA-Z0-9_-]+)(?:="([^"]*)")?/g;
    let am;
    while ((am = attrRe.exec(attrStr)) !== null) {
      if (am[1]) el.setAttribute(am[1], am[2] !== undefined ? am[2] : '');
    }
    const top = stack[stack.length - 1];
    top.appendChild(el);
    if (el.id) idMap.set(el.id, el);
    if (!voidTags.has(tag) && !attrStr.trim().endsWith('/')) stack.push(el);
  }
}

const idMap = new Map();
const docBody = new FakeElement('body');
const docRoot = new FakeElement('html');
docRoot.appendChild(new FakeElement('head'));
docRoot.appendChild(docBody);

for (const m of htmlText.matchAll(/<([a-zA-Z0-9]+)\b([^>]*\bid="([^"]+)"[^>]*)>/gi)) {
  const el = new FakeElement(m[1], m[3]);
  const clsM = m[2].match(/\bclass="([^"]*)"/i);
  if (clsM) el.className = clsM[1];
  const valM = m[2].match(/\bvalue="([^"]*)"/i);
  if (valM) el.value = valM[1];
  docBody.appendChild(el);
  idMap.set(m[3], el);
}

// Also mount modal children inside mp3-export-modal so modal.querySelectorAll works
const modalOuterStart = htmlText.indexOf('<div id="mp3-export-modal"');
const modalInnerStart = htmlText.indexOf('>', modalOuterStart) + 1;
const modalEnd = htmlText.indexOf('<!-- Universal App Toast -->');
const modalInnerHtml = htmlText.slice(modalInnerStart, modalEnd);
const modalContainer = idMap.get('mp3-export-modal');
if (modalContainer) {
  parseSimpleHTMLInto(modalContainer, modalInnerHtml);
  idMap.set('mp3-export-modal', modalContainer);
}

const winListeners = {};
const storageMap = new Map();
const localStorage = {
  getItem: (k) => storageMap.has(k) ? storageMap.get(k) : null,
  setItem: (k, v) => storageMap.set(k, String(v)),
  removeItem: (k) => storageMap.delete(k),
};
const fakeWindow = {
  location: { hash: '#/doc/1', origin: 'http://127.0.0.1:8095', protocol: 'http:', hostname: '127.0.0.1' },
  parent: null,
  screen: { availWidth: 1280, availHeight: 800 },
  scrollY: 0,
  scrollTo: () => {},
  addEventListener: (ev, fn) => { (winListeners[ev] = winListeners[ev] || []).push(fn); },
  open: () => null,
};
fakeWindow.parent = fakeWindow;

const downloadedAnchors = [];
const fakeDocument = {
  body: docBody,
  documentElement: docRoot,
  visibilityState: 'visible',
  getElementById: (id) => idMap.get(id) || null,
  querySelector: (sel) => docBody.querySelector(sel),
  querySelectorAll: (sel) => docBody.querySelectorAll(sel),
  createElement: (tag) => {
    const el = new FakeElement(tag === 'template' ? 'div' : tag);
    if (String(tag).toLowerCase() === 'a') {
      el.click = () => downloadedAnchors.push({ href: el.href, download: el.getAttribute('download') });
    }
    return el;
  },
  createDocumentFragment: () => new FakeElement('fragment'),
  addEventListener: () => {},
};
Object.defineProperty(FakeElement.prototype, 'content', {
  get() {
    const frag = new FakeElement('fragment');
    frag.children = this.children;
    return frag;
  }
});

const flushMicrotasks = () => new Promise(res => setTimeout(res, 25));

const fakeFetch = async (url, opts = {}) => {
  const u = String(url);
  fetchCalls.push({ url: u, opts });
  if (u === '/vocab/api/tts/export-mp3') {
    jobPollCount = 0;
    return { ok: true, status: 200, json: async () => ({ job_id: 'job_abc', total: 2, status: 'running', filename: 'test.mp3' }) };
  }
  if (u === '/vocab/api/tts/export-mp3/job_abc/status') {
    jobPollCount++;
    return {
      ok: true,
      status: 200,
      json: async () => ({
        job_id: 'job_abc',
        status: 'done',
        completed: 2,
        total: 2,
        stage_ar: 'جاهز للتحميل',
        file_size_bytes: 123456,
        filename: 'vocab_1_to_2.mp3',
        download_url: '/vocab/api/tts/export-mp3/job_abc/download'
      })
    };
  }
  if (u === '/vocab/api/tts/export-mp3/job_abc/cancel') {
    return { ok: true, status: 200, json: async () => ({ job_id: 'job_abc', status: 'cancelled' }) };
  }
  if (u === '/api/clips') {
    return { ok: true, status: 200, json: async () => ({ total: mockClips.length, special_total: 30, items: mockClips }) };
  }
  if (u === '/api/documents') {
    return { ok: true, status: 200, json: async () => [{ id: 1, title: 'Werkstatt B2', filename: 'w.txt', file_type: 'seed', total_words: 25 }] };
  }
  if (u === '/api/documents/1/words') {
    return { ok: true, status: 200, json: async () => ({ document: { id: 1, title: 'Werkstatt B2' }, words: mockDocWords }) };
  }
  if (u.includes('/enrichment-status')) {
    return { ok: true, status: 200, json: async () => ({ doc_id: 1, state: 'done', pct: 100, total: 25 }) };
  }
  if (u.includes('/group-reviews')) {
    return { ok: true, status: 200, json: async () => ({ items: [] }) };
  }
  return { ok: true, status: 200, json: async () => ({}) };
};

const ctx = {
  window: fakeWindow,
  document: fakeDocument,
  localStorage,
  fetch: fakeFetch,
  Audio: class { play() { return Promise.resolve(); } pause() {} },
  CSS: { escape: (s) => String(s) },
  Node: { ELEMENT_NODE: 1, TEXT_NODE: 3 },
  setTimeout, clearTimeout, setInterval, clearInterval,
  requestAnimationFrame: (fn) => setTimeout(fn, 0),
  console, Math, Date, JSON, Array, Object, String, Number, Boolean, RegExp, Set, Map, Promise, Error, encodeURIComponent, parseInt, parseFloat, isNaN,
};
ctx.globalThis = ctx;

(async () => {
  vm.runInNewContext(appScript, ctx);
  await flushMicrotasks();

  const cardsEl = idMap.get('cards-container');
  // 1. Open MP3 panel on regular document cards (25 cards)
  idMap.get('mp3-export-toggle-btn').click();
  await flushMicrotasks();
  assert(!idMap.get('mp3-export-modal').classList.contains('hidden'), 'MP3 modal must open');
  assert(docBody.classList.contains('mp3-panel-open'), 'Body must have mp3-panel-open class');
  assert(idMap.get('mp3-pattern-preview').textContent.includes('das Tal'), 'Pattern preview must show first word');
  assert(idMap.get('mp3-pattern-preview').textContent.includes('(20 كلمة)'), 'Default range 1..20 must show 20 words');

  // 2. Per-card selection + Shift+Click range select (#1 to #4)
  const btn1 = cardsEl.querySelector('[data-mp3-select-id="1"]');
  const btn4 = cardsEl.querySelector('[data-mp3-select-id="4"]');
  assert(btn1 && btn4, 'Document cards must render per-card MP3 toggle button');
  btn1.click({ shiftKey: false });
  btn4.click({ shiftKey: true });
  await flushMicrotasks();
  assert.strictEqual(idMap.get('mp3-manual-count').textContent, '4');
  assert.strictEqual(idMap.get('mp3-export-sel-badge').textContent, '4');
  assert(cardsEl.querySelector('[data-word-card="2"]').classList.contains('card-mp3-selected'), 'Shift+click must select card #2');

  // Switch back to Range and test range 1..2 + repeat 3 + silence 5s + Arabic + Example + 0.85x
  idMap.get('mp3-mode-range-btn').click();
  const fromIn = idMap.get('mp3-range-from');
  const toIn = idMap.get('mp3-range-to');
  fromIn.value = '1'; fromIn.dispatchEvent({ type: 'input', target: fromIn });
  toIn.value = '2'; toIn.dispatchEvent({ type: 'input', target: toIn });
  idMap.get('mp3-export-modal').querySelector('[data-mp3-silence="5"]').click();
  const incAr = idMap.get('mp3-include-arabic');
  incAr.checked = true; incAr.dispatchEvent({ type: 'change', target: incAr });
  const incEx = idMap.get('mp3-include-example');
  incEx.checked = true; incEx.dispatchEvent({ type: 'change', target: incEx });
  idMap.get('mp3-export-modal').querySelector('[data-mp3-speed="0.85"]').click();
  await flushMicrotasks();
  assert(idMap.get('mp3-pattern-preview').textContent.includes('سكون 5ث'));
  assert(idMap.get('mp3-pattern-preview').textContent.includes('المعنى العربي'));
  assert(idMap.get('mp3-pattern-preview').textContent.includes('المثال الألماني'));

  // Start export and verify POST payload + polling + auto download
  idMap.get('mp3-start-export-btn').click();
  await flushMicrotasks();
  const postCall = fetchCalls.find(c => c.url === '/vocab/api/tts/export-mp3');
  assert(postCall, 'Must POST to /vocab/api/tts/export-mp3');
  const sentBody = JSON.parse(postCall.opts.body);
  assert.strictEqual(sentBody.items.length, 2);
  assert.strictEqual(sentBody.items[0].word, 'das Tal');
  assert.strictEqual(sentBody.items[0].arabic, 'الوادي');
  assert.strictEqual(sentBody.items[0].example_de, 'Das ist ZebraWort_01.');
  assert.strictEqual(sentBody.repeat_count, 3);
  assert.strictEqual(sentBody.silence_seconds, 5);
  assert.strictEqual(sentBody.include_arabic, true);
  assert.strictEqual(sentBody.include_example, true);
  assert.strictEqual(sentBody.rate, 0.85);
  assert.strictEqual(downloadedAnchors.length, 1);
  assert.strictEqual(downloadedAnchors[0].href, '/vocab/api/tts/export-mp3/job_abc/download');
  assert(!idMap.get('mp3-download-ready-box').classList.contains('hidden'));

  // 3. Switch to Clipboard Cards (121 cards) and verify range & per-card selection work on كروت الحافظة!
  idMap.get('mp3-modal-close-btn').click();
  idMap.get('rotation-review-toggle-btn').click();
  for (const fn of (winListeners.hashchange || [])) await fn();
  await flushMicrotasks();
  assert.strictEqual(fakeWindow.location.hash, '#/clipboard');
  assert.strictEqual(cardsEl.querySelectorAll('[data-clip-card]').length, 121);

  idMap.get('mp3-export-toggle-btn').click();
  idMap.get('mp3-export-modal').querySelector('[data-mp3-quick-range="100"]').click();
  await flushMicrotasks();
  assert(idMap.get('mp3-pattern-preview').textContent.includes('der Schatten'), 'Clipboard preview must show first clip');
  assert(idMap.get('mp3-pattern-preview').textContent.includes('(100 كلمة)'), 'Quick range 100 must select 100 clipboard cards');

  const clipSelBtn = cardsEl.querySelector('[data-mp3-select-id="121"]');
  assert(clipSelBtn, 'Clipboard card must render per-card MP3 toggle button');
  clipSelBtn.click({ shiftKey: false });
  await flushMicrotasks();
  assert.strictEqual(idMap.get('mp3-manual-count').textContent, '1');
  assert(cardsEl.querySelector('[data-clip-card="121"]').classList.contains('card-mp3-selected'));

  // Test clear manual selection and 'من هنا' / 'إلى هنا' 2-click range shortcuts
  idMap.get('mp3-clear-manual-btn').click();
  await flushMicrotasks();
  assert.strictEqual(idMap.get('mp3-manual-count').textContent, '0');
  const fromShortBtn = cardsEl.querySelector('[data-mp3-range-from="2"]');
  const toShortBtn = cardsEl.querySelector('[data-mp3-range-to="11"]');
  assert(fromShortBtn && toShortBtn, 'Range shortcut buttons must render on cards');
  fromShortBtn.click();
  toShortBtn.click();
  await flushMicrotasks();
  assert.strictEqual(idMap.get('mp3-range-from').value, '2');
  assert.strictEqual(idMap.get('mp3-range-to').value, '11');
  assert(idMap.get('mp3-pattern-preview').textContent.includes('(10 كلمة)'));

  console.log('MP3_EXPORTER_UI_E2E_OK');
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    harness_path.write_text(harness_js, encoding="utf-8")
    res = subprocess.run(["node", str(harness_path), str(index_path)], capture_output=True, text=True)
    assert res.returncode == 0, f"MP3 Exporter Node E2E failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "MP3_EXPORTER_UI_E2E_OK" in res.stdout
