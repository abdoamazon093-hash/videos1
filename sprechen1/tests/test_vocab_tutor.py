import io
import os
os.environ["DB_PATH"] = "/tmp/test_vocab_tutor_isolated.db"
os.environ["COACH_URL"] = "http://127.0.0.1:9"
import pytest
from fastapi.testclient import TestClient
import docx
from pypdf import PdfWriter

from app.main import app
from app.db import init_db, get_db
from app.services.seeder import seed_werkstatt_b2
from app.services.extractor import (
    clean_for_tts,
    clean_for_youglish,
    extract_from_docx,
    extract_from_pdf,
    extract_vocabulary_from_file
)
from app.services.gemini_enricher import build_fallback_examples, rule_based_verb_check
from app.services.html_exporter import generate_standalone_html
from app.telegram_backup import create_safe_sqlite_backup


@pytest.fixture(scope="session", autouse=True)
def setup_test_db():
    for suffix in ("", "-wal", "-shm"):
        p = f"/tmp/test_vocab_tutor_isolated.db{suffix}"
        if os.path.exists(p):
            os.remove(p)
    init_db()
    seed_werkstatt_b2()


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_clean_for_tts_and_youglish():
    assert clean_for_tts("Chefsekretärin, -nen") == "Chefsekretärin"
    assert clean_for_tts("her/richten") == "herrichten"
    assert clean_for_tts("sich ein/fügen in + AKK") == "sich einfügen in"
    assert clean_for_tts("-n") == "Endung n"
    assert clean_for_tts("der/das Safe") == "der Safe"

    assert clean_for_youglish("der Kommilitone") == "Kommilitone"
    assert clean_for_youglish("die Charakterbildung") == "Charakterbildung"
    assert clean_for_youglish("sich einfügen") == "einfügen"


def test_rule_based_verb_check():
    is_v, perf = rule_based_verb_check("aus/führen")
    assert is_v is True
    assert "ausführen" in perf

    is_v2, perf2 = rule_based_verb_check("weg/brechen")
    assert is_v2 is True
    assert "ist" in perf2

    examples = build_fallback_examples("herrichten", "herrichten", "يجهز", "vorbereiten")
    assert len(examples) == 3
    assert examples[0]["tag"] == "سياق B2 تطبيقي"


def test_docx_extractor():
    doc = docx.Document()
    table = doc.add_table(rows=1, cols=3)
    hdr = table.rows[0].cells
    hdr[0].text = "Deutsch"
    hdr[1].text = "Arabisch"
    hdr[2].text = "Seite"

    row = table.add_row().cells
    row[0].text = "her/richten"
    row[1].text = "يصلح ويجهز"
    row[2].text = "5"

    bio = io.BytesIO()
    doc.save(bio)
    bio.seek(0)

    items = extract_from_docx(bio.getvalue())
    assert len(items) == 1
    assert items[0]["word"] == "her/richten"
    assert items[0]["arabic"] == "يصلح ويجهز"
    assert items[0]["page"] == 5


def test_pdf_extractor():
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    bio = io.BytesIO()
    writer.write(bio)
    bio.seek(0)

    # Empty blank page returns empty list without error
    items = extract_from_pdf(bio.getvalue())
    assert isinstance(items, list)


def test_standalone_html_export():
    html = generate_standalone_html(1)
    assert "<!DOCTYPE html>" in html
    assert "قاموس" in html
    assert "embedded-data" in html
    assert "Chefsekretärin" in html


def test_safe_sqlite_backup():
    backup_file = create_safe_sqlite_backup()
    assert backup_file.exists()
    assert backup_file.name.endswith(".db.gz")
    assert backup_file.stat().st_size > 500


def test_api_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["app"] == "vocab_tutor"
    assert data["service"] == "sprechen1_vocab_tutor"


def test_api_documents(client):
    res = client.get("/api/documents")
    assert res.status_code == 200
    docs = res.json()
    assert len(docs) >= 1
    assert docs[0]["title"] == "Werkstatt B2 (563 كلمة)"
    assert docs[0]["total_words"] == 563


def test_api_words_and_filtering(client):
    res = client.get("/api/documents/1/words?status=all&sort=original")
    assert res.status_code == 200
    data = res.json()
    assert data["total_count"] == 563
    first_word = data["words"][0]
    assert first_word["word"] == "Chefsekretärin, -nen"

    # Default alphabetical sort
    res_alpha = client.get("/api/documents/1/words?status=all")
    assert res_alpha.status_code == 200
    assert res_alpha.json()["words"][0]["word"] == "abarbeiten"

    # Filter verbs
    res_verbs = client.get("/api/documents/1/words?status=verbs")
    assert res_verbs.status_code == 200
    verbs_data = res_verbs.json()
    assert verbs_data["total_count"] > 50
    assert all(w["is_verb"] or w["perfekt"] for w in verbs_data["words"])

    # Search filter
    res_search = client.get("/api/documents/1/words?q=Sauerstoff")
    assert res_search.status_code == 200
    assert len(res_search.json()["words"]) >= 1


def test_api_learned_and_review_toggle(client):
    # Ensure fresh baseline
    client.post("/api/documents/1/reset-progress")

    # Toggle learned
    res1 = client.post("/api/words/1/learned")
    assert res1.status_code == 200
    assert res1.json()["is_learned"] is True

    # Toggle review
    res2 = client.post("/api/words/1/review")
    assert res2.status_code == 200
    assert res2.json()["is_review"] is True

    # Check words query reflects changes
    res3 = client.get("/api/documents/1/words?status=learned")
    assert any(w["id"] == 1 for w in res3.json()["words"])

    # Reset progress
    res4 = client.post("/api/documents/1/reset-progress")
    assert res4.status_code == 200


def test_api_upload_docx(client):
    doc = docx.Document()
    table = doc.add_table(rows=1, cols=2)
    hdr = table.rows[0].cells
    hdr[0].text = "Deutsch"
    hdr[1].text = "Arabisch"

    r1 = table.add_row().cells
    r1[0].text = "auf/stehen"
    r1[1].text = "يستيقظ"

    r2 = table.add_row().cells
    r2[0].text = "die Prüfung, -en"
    r2[1].text = "الامتحان"

    bio = io.BytesIO()
    doc.save(bio)
    bio.seek(0)

    files = {"file": ("test_wortliste.docx", bio.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")}
    res = client.post("/api/upload", data={"title": "Test Liste"}, files=files)
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "success"
    assert body["total_words"] == 2
    assert body["title"] == "Test Liste"

    # Clean up test document
    if "document_id" in body:
        client.delete(f"/api/documents/{body['document_id']}")


def test_api_backup_status(client):
    res = client.get("/api/backup/status")
    assert res.status_code == 200
    data = res.json()
    assert "total_backups" in data
    assert data["total_backups"] >= 1


def test_block_format_docx_extraction():
    doc = docx.Document()
    doc.add_paragraph("الحافظة الذكية الدائمة — مصحح الألمانية")
    doc.add_paragraph("إجمالي الكلمات: 2")
    doc.add_paragraph("1. الكلمة / الجملة الألمانية: Ich habe Angst.")
    doc.add_paragraph("الترجمة بالعربي: أنا خائف.")
    doc.add_paragraph("الشرح والملاحظات: • تستخدم مع حالة Akk.")
    doc.add_paragraph("• (1) Ich habe immer Angst vor Hunden.")
    doc.add_paragraph("الترجمة: أنا دائما أخاف من الكلاب.")
    doc.add_paragraph("____________________________________________________________")
    doc.add_paragraph("2. الكلمة / الجملة الألمانية: zufriedenstellend")
    doc.add_paragraph("الترجمة بالعربي: مقنع / مرضي")

    bio = io.BytesIO()
    doc.save(bio)
    bio.seek(0)

    items = extract_from_docx(bio.getvalue())
    assert len(items) == 2
    assert items[0]["word"] == "Ich habe Angst."
    assert items[0]["arabic"] == "أنا خائف."
    assert len(items[0]["examples"]) >= 2
    assert items[1]["word"] == "zufriedenstellend"
    assert items[1]["arabic"] == "مقنع / مرضي"


def test_six_column_verbs_docx_extraction():
    doc = docx.Document()
    # Add a title table (1 row 1 col) that should be skipped
    doc.add_table(rows=1, cols=1).rows[0].cells[0].text = "أهم الأفعال في الماضي"

    table = doc.add_table(rows=1, cols=6)
    hdr = table.rows[0].cells
    hdr[0].text = "#"
    hdr[1].text = "Infinitiv (المصدر)"
    hdr[2].text = "Präteritum (er/sie/es)"
    hdr[3].text = "Perfekt (hat / ist + P.II)"
    hdr[4].text = "المعنى بالعربية"
    hdr[5].text = "مثال في الماضي (B2)"

    r1 = table.add_row().cells
    r1[0].text = "1"
    r1[1].text = "abschließen"
    r1[2].text = "schloss ab"
    r1[3].text = "hat abgeschlossen"
    r1[4].text = "يُنهي / يُبرم (عقداً)"
    r1[5].text = "Er schloss sein Studium erfolgreich ab."

    r2 = table.add_row().cells
    r2[0].text = "2"
    r2[1].text = "ablehnen"
    r2[2].text = "lehnte ab"
    r2[3].text = "hat abgelehnt"
    r2[4].text = "يرفض"
    r2[5].text = "Die Firma hat den Antrag abgelehnt."

    bio = io.BytesIO()
    doc.save(bio)
    bio.seek(0)

    items = extract_from_docx(bio.getvalue())
    assert len(items) == 2
    # Verify word is NOT the row number "1"
    assert items[0]["word"] == "abschließen"
    assert items[0]["arabic"] == "يُنهي / يُبرم (عقداً)"
    assert items[0]["perfekt"] == "hat abgeschlossen"
    assert items[0]["praeteritum"] == "schloss ab"
    assert len(items[0]["examples"]) == 1
    assert "Er schloss sein Studium" in items[0]["examples"][0]["de"]

    assert items[1]["word"] == "ablehnen"
    assert items[1]["arabic"] == "يرفض"
    assert items[1]["perfekt"] == "hat abgelehnt"
    assert items[1]["praeteritum"] == "lehnte ab"


def test_download_docx_template(client):
    res = client.get("/api/upload/template/docx")
    assert res.status_code == 200
    assert len(res.content) > 1000
    assert "attachment" in res.headers.get("content-disposition", "")


def test_dual_persistence_and_sync_endpoints(client):
    # 1. Test toggle with explicit state idempotency
    res_l1 = client.post("/api/words/1/learned?state=true")
    assert res_l1.status_code == 200
    assert res_l1.json()["is_learned"] is True

    # Repeated true does not flip back
    res_l2 = client.post("/api/words/1/learned?state=true")
    assert res_l2.status_code == 200
    assert res_l2.json()["is_learned"] is True

    res_l3 = client.post("/api/words/1/learned?state=false")
    assert res_l3.status_code == 200
    assert res_l3.json()["is_learned"] is False

    # 2. Test bulk sync progress
    sync_payload = {
        "learned_ids": [1, 2],
        "review_ids": [2, 3]
    }
    res_sync = client.post("/api/documents/1/sync-progress", json=sync_payload)
    assert res_sync.status_code == 200
    assert res_sync.json()["status"] == "success"

    # Verify status in words list
    res_words = client.get("/api/documents/1/words?status=all")
    assert res_words.status_code == 200
    words_map = {w["id"]: w for w in res_words.json()["words"]}
    assert words_map[1]["is_learned"] is True
    assert words_map[2]["is_learned"] is True
    assert words_map[2]["is_review"] is True
    assert words_map[3]["is_review"] is True

    # 3. Test clear-review endpoint
    res_clear_rev = client.post("/api/documents/1/clear-review")
    assert res_clear_rev.status_code == 200
    assert res_clear_rev.json()["status"] == "success"

    # Verify reviews are cleared but learned status remains
    res_words_after = client.get("/api/documents/1/words?status=all")
    words_map_after = {w["id"]: w for w in res_words_after.json()["words"]}
    assert words_map_after[1]["is_learned"] is True
    assert words_map_after[2]["is_learned"] is True
    assert words_map_after[2]["is_review"] is False
    assert words_map_after[3]["is_review"] is False

    # Cleanup reset progress
    client.post("/api/documents/1/reset-progress")


@pytest.mark.anyio
async def test_auto_translation_enrichment_for_missing_arabic():
    from app.services.gemini_enricher import enrich_vocabulary_batch
    raw_verbs = [
        {"word": "abnehmen", "arabic": "", "synonym": "+D+A", "page": 2, "examples": [{"tag": "مثال", "de": "Ich nehme dir den Koffer ab.", "ar": ""}]},
        {"word": "abtrocknen", "arabic": "", "synonym": "+A", "page": 2, "examples": [{"tag": "مثال", "de": "Sie trocknet das Geschirr ab.", "ar": ""}]}
    ]
    enriched = await enrich_vocabulary_batch(raw_verbs)
    assert len(enriched) == 2
    # Verify non-empty Arabic translation with multiple meanings
    assert enriched[0]["arabic"]
    assert "ينقص" in enriched[0]["arabic"] or "يأخذ" in enriched[0]["arabic"] or "يخفف" in enriched[0]["arabic"]
    assert enriched[0]["perfekt"] == "hat abgenommen"
    assert enriched[0]["praeteritum"] == "nahm ab"
    # Verify example translation
    assert enriched[0]["examples"][0]["ar"]


def test_pdf_case_pattern_extraction():
    from app.services.extractor import parse_lines_to_vocab
    sample_lines = [
        ("abnehmen +D+A Ich nehme dir den Koffer ab.", 2),
        ("abtrocknen +A Sie trocknet das Geschirr ab.", 2),
        ("anschauen (+D)+A Ich schaue mir den neuen Film an.", 2)
    ]
    items = parse_lines_to_vocab(sample_lines)
    assert len(items) == 3
    assert items[0]["word"] == "abnehmen"
    assert items[0]["synonym"] == ""
    assert items[0]["grammatical_case"] == "both"
    assert items[0]["examples"][0]["de"] == "Ich nehme dir den Koffer ab."
    assert items[2]["word"] == "anschauen"
    assert items[2]["synonym"] == ""
    assert items[2]["grammatical_case"] == "both"


def test_page_relative_word_numbering(client):
    """
    Verifies that with sort=original, word numbering starts strictly from 1
    up to the last word on that page, and does NOT expose raw database IDs.
    """
    res = client.get("/api/documents/1/words?page=all&sort=original")
    assert res.status_code == 200
    words = res.json()["words"]

    # Group words by page and verify each page starts at 1
    from collections import defaultdict
    page_words = defaultdict(list)
    for w in words:
        page_words[w["page"]].append(w)

    for p, p_list in page_words.items():
        assert p_list[0]["page_word_num"] == 1, f"Page {p} should start numbering at 1"
        for idx, item in enumerate(p_list, 1):
            assert item["page_word_num"] == idx, f"Word {idx} on page {p} has incorrect page_word_num"

    # Specific page query test
    res_p2 = client.get("/api/documents/1/words?page=2&sort=original")
    assert res_p2.status_code == 200
    words_p2 = res_p2.json()["words"]
    assert words_p2[0]["page_word_num"] == 1

    res_p3 = client.get("/api/documents/1/words?page=3&sort=original")
    assert res_p3.status_code == 200
    words_p3 = res_p3.json()["words"]
    assert words_p3[0]["page_word_num"] == 1

    # Verify HTML exporter includes page_word_num
    from app.services.html_exporter import generate_standalone_html
    html_out = generate_standalone_html(1)
    assert "page_word_num" in html_out


def test_alphabetical_word_ordering_and_numbering(client):
    """
    Verifies that with sort=alpha, word numbering starts from 1
    and proceeds in strict alphabetical order (A to Z) until the last word.
    """
    # 1. Test Document 1 (Werkstatt B2)
    res1 = client.get("/api/documents/1/words?sort=alpha")
    assert res1.status_code == 200
    words1 = res1.json()["words"]
    assert len(words1) == 563
    assert words1[0]["word"] == "abarbeiten"
    assert words1[0]["page_word_num"] == 1
    assert words1[-1]["word"] == "Zypern"
    assert words1[-1]["page_word_num"] == 563

    for idx, w in enumerate(words1, 1):
        assert w["page_word_num"] == idx

    # 2. Test Document 16 (Verben mit Dativ und Akkusativ) if present
    res16 = client.get("/api/documents/16/words?sort=alpha")
    if res16.status_code == 200:
        words16 = res16.json()["words"]
        assert len(words16) == 252
        assert words16[0]["word"] == "abnehmen"
        assert words16[0]["page_word_num"] == 1
        assert words16[-1]["word"] == "zerstören"
        assert words16[-1]["page_word_num"] == 252


def test_dropdown_case_options_and_sorting(client):
    """
    Verifies that the dropdown options for Akkusativ only and Dativ only
    return strictly the matching verbs with continuous sequential numbering.
    """
    from app.routers.vocab import classify_case

    # Unit checks on classification
    assert classify_case("+A") == "akk"
    assert classify_case("+AKK") == "akk"
    assert classify_case("+ AKK") == "akk"
    assert classify_case("+D") == "dat"
    assert classify_case("+DAT") == "dat"
    assert classify_case("+ DAT") == "dat"
    assert classify_case("+D+A") == "both"
    assert classify_case("(+D)+A") == "both"
    assert classify_case("+D(+A)") == "both"
    assert classify_case("", "helfen (+D)") == "dat"
    assert classify_case("", "helfen", is_verb=True) == "dat"
    assert classify_case("", "schenken", is_verb=True) == "both"
    assert classify_case("", "ertragen", is_verb=True) == "akk"
    assert classify_case("", "existieren", is_verb=True) == "none"
    assert classify_case("Kein Fall", "Buch") == "none"
    assert classify_case("sich ein/fügen in + AKK") == "akk"
    assert classify_case("bei/tragen zu + DAT") == "dat"
    assert classify_case("beitragen zu", is_verb=True) == "dat"

    # Create self-contained test document with mixed cases
    doc = docx.Document()
    table = doc.add_table(rows=1, cols=3)
    hdr = table.rows[0].cells
    hdr[0].text = "Verb"
    hdr[1].text = "Kasus"
    hdr[2].text = "Bedeutung"

    test_data = [
        ("helfen", "+D", "يساعد"),
        ("sehen", "+A", "يرى"),
        ("schenken", "+D+A", "يهدي"),
        ("antworten", "+D", "يجيب"),
        ("fragen", "+A", "يسأل"),
        ("geben", "(+D)+A", "يعطي"),
        ("das Buch", "Nomen", "كتاب"),
    ]
    for v, k, b in test_data:
        r = table.add_row().cells
        r[0].text = v
        r[1].text = k
        r[2].text = b

    bio = io.BytesIO()
    doc.save(bio)
    bio.seek(0)

    files = {"file": ("cases_dropdown_test.docx", bio.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")}
    res_up = client.post("/api/upload", data={"title": "Cases Dropdown Test"}, files=files)
    assert res_up.status_code == 200
    doc_id = res_up.json()["document_id"]

    try:
        # 1. Akkusativ only option (sort=akk_only)
        res_akk = client.get(f"/api/documents/{doc_id}/words?sort=akk_only")
        assert res_akk.status_code == 200
        words_akk = res_akk.json()["words"]
        assert len(words_akk) == 2  # fragen, sehen
        assert all(w["grammatical_case"] == "akk" for w in words_akk)
        assert words_akk[0]["page_word_num"] == 1
        assert words_akk[1]["page_word_num"] == 2

        # 2. Dativ only option (sort=dat_only)
        res_dat = client.get(f"/api/documents/{doc_id}/words?sort=dat_only")
        assert res_dat.status_code == 200
        words_dat = res_dat.json()["words"]
        assert len(words_dat) == 2  # antworten, helfen
        assert all(w["grammatical_case"] == "dat" for w in words_dat)
        assert words_dat[0]["page_word_num"] == 1
        assert words_dat[1]["page_word_num"] == 2

        # 3. Both only option (sort=both_only)
        res_both = client.get(f"/api/documents/{doc_id}/words?sort=both_only")
        assert res_both.status_code == 200
        words_both = res_both.json()["words"]
        assert len(words_both) == 2  # geben, schenken
        assert all(w["grammatical_case"] == "both" for w in words_both)

        # 4. Grouped mode (sort=akk_then_dat)
        res_grouped = client.get(f"/api/documents/{doc_id}/words?sort=akk_then_dat")
        assert res_grouped.status_code == 200
        words_grouped = res_grouped.json()["words"]
        assert len(words_grouped) == 7
        for idx, w in enumerate(words_grouped, 1):
            assert w["page_word_num"] == idx
        # Akkusativ first, then both, then Dativ, then none
        assert words_grouped[0]["grammatical_case"] == "akk"
        assert words_grouped[1]["grammatical_case"] == "akk"
        assert words_grouped[2]["grammatical_case"] == "both"
        assert words_grouped[3]["grammatical_case"] == "both"
        assert words_grouped[4]["grammatical_case"] == "dat"
        assert words_grouped[5]["grammatical_case"] == "dat"
        assert words_grouped[6]["grammatical_case"] == "none"

    finally:
        client.delete(f"/api/documents/{doc_id}")


def test_frontend_javascript_syntax_validity_and_cache_headers(client):
    """
    Guarantees that index.html contains valid JavaScript syntax,
    preventing any frontend white-screen syntax regressions, and checks
    anti-caching headers and dynamic version API.
    """
    import subprocess
    import re
    from pathlib import Path

    # 1. Verify index.html Cache-Control headers
    res = client.get("/")
    assert res.status_code == 200
    cache_control = res.headers.get("cache-control", "")
    assert "no-cache" in cache_control
    assert "no-store" in cache_control

    # 2. Verify /api/version
    v_res = client.get("/api/version")
    assert v_res.status_code == 200
    version_data = v_res.json()
    assert "version" in version_data
    assert version_data["version"].startswith("v") or len(version_data["version"]) > 0

    # 3. Validate all inline scripts in index.html with Node.js syntax checker
    index_path = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"
    assert index_path.exists()
    content = index_path.read_text(encoding="utf-8")

    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", content, re.DOTALL)
    assert len(scripts) >= 1, "Expected at least 1 inline script in index.html"

    for idx, script_body in enumerate(scripts):
        proc = subprocess.run(
            ["node", "--check", "-"],
            input=script_body,
            text=True,
            capture_output=True
        )
        assert proc.returncode == 0, f"Script block #{idx} in index.html has syntax error:\n{proc.stderr}"


def test_case_options_always_available_across_all_documents(client):
    """
    Guarantees that Akkusativ and Dativ filtering and classification
    function across all documents (including Doc 1 Werkstatt B2),
    and that HTML options are always visible.
    """
    from pathlib import Path

    # Check Doc 1 (Werkstatt B2) has classified Akkusativ and Dativ verbs
    res_doc1 = client.get("/api/documents/1/words")
    assert res_doc1.status_code == 200
    words = res_doc1.json()["words"]
    akk_words = [w for w in words if w["grammatical_case"] == "akk"]
    dat_words = [w for w in words if w["grammatical_case"] == "dat"]
    assert len(akk_words) > 0, "Doc 1 must have classified Akkusativ verbs"
    assert len(dat_words) > 0, "Doc 1 must have classified Dativ verbs"

    # Filter Doc 1 with sort=akk_only
    res_akk = client.get("/api/documents/1/words?sort=akk_only")
    assert res_akk.status_code == 200
    akk_sorted = res_akk.json()["words"]
    assert len(akk_sorted) == len(akk_words)
    assert all(w["grammatical_case"] == "akk" for w in akk_sorted)
    for idx, w in enumerate(akk_sorted, 1):
        assert w["page_word_num"] == idx

    # Filter Doc 1 with sort=dat_only
    res_dat = client.get("/api/documents/1/words?sort=dat_only")
    assert res_dat.status_code == 200
    dat_sorted = res_dat.json()["words"]
    assert len(dat_sorted) == len(dat_words)
    assert all(w["grammatical_case"] == "dat" for w in dat_sorted)
    for idx, w in enumerate(dat_sorted, 1):
        assert w["page_word_num"] == idx

    # Verify options in index.html are not hidden
    index_path = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"
    content = index_path.read_text(encoding="utf-8")
    assert 'value="akk_only"' in content
    assert 'value="dat_only"' in content
    assert 'value="both_only"' in content
    assert 'value="akk_then_dat"' in content
    # Ensure options are not hidden in updateCountsAndBadges
    assert 'optAkk.hidden = true' not in content
    assert 'optDat.hidden = true' not in content


def test_add_from_clipboard_and_deduplication(client):
    """
    Test adding a word from smart clipboard into Vocab Tutor dictionary,
    verifying deduplication, persistence, and proper response format.
    """
    import uuid
    unique_word = f"Kabel_{uuid.uuid4().hex[:6]}"
    payload = {
        "text": unique_word,
        "arabic": "كابل / سلك كهربائي",
        "label": "مضافة من الحافظة"
    }

    # 1. First addition should succeed
    res = client.post("/api/vocab/add-from-clipboard", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "added"
    assert data["exists"] is False
    assert data["word"]["word"] == unique_word
    assert data["word"]["arabic"] == "كابل / سلك كهربائي"
    assert data["word"]["from_clipboard"] is True

    # 2. Duplicate addition should return already_exists
    dup_res = client.post("/api/vocab/add-from-clipboard", json=payload)
    assert dup_res.status_code == 200
    dup_data = dup_res.json()
    assert dup_data["status"] == "already_exists"
    assert dup_data["exists"] is True
    assert "موجودة بالفعل" in dup_data["message"]
    assert data["word"]["spokenWord"] == unique_word

    # 3. Upgrade existing word to is_special without creating a duplicate
    up_res = client.post("/api/vocab/add-from-clipboard", json={**payload, "is_special": True})
    assert up_res.status_code == 200
    up_data = up_res.json()
    assert up_data["status"] == "already_exists"
    assert up_data["upgraded_to_special"] is True
    assert up_data["word"]["is_special"] is True

    # 4. Normal save over special word must NOT downgrade it
    no_down_res = client.post("/api/vocab/add-from-clipboard", json={**payload, "is_special": False})
    assert no_down_res.status_code == 200
    assert no_down_res.json()["word"]["is_special"] is True


def test_floating_toolbar_dom_before_script_and_buttons(client):
    """
    Regression test for v19/v21: ensures #selection-popup, #vocab-clips-drawer,
    #vocab-assistant-drawer, and #app-toast appear in DOM BEFORE the inline <script>
    so setupSelectionPopup() never exits early with null DOM elements.
    """
    from pathlib import Path
    index_path = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"
    content = index_path.read_text(encoding="utf-8")

    script_pos = content.index("<script>\n    (function")
    for elem_id in [
        'id="selection-popup"',
        'id="vocab-clips-drawer"',
        'id="vocab-assistant-drawer"',
        'id="app-toast"',
    ]:
        pos = content.index(elem_id)
        assert pos < script_pos, f"{elem_id} must be defined BEFORE inline <script> executes"
        assert content.count(elem_id) == 1, f"{elem_id} must appear exactly once"

    for btn_id in ['id="sel-btn-copy"', 'id="sel-btn-clip"', 'id="sel-btn-special"', 'id="sel-btn-speak"', 'id="sel-btn-ask"']:
        assert btn_id in content

    # Ultra-slim single top chrome, click-only drawer controls, and drawer filter tabs
    for ctrl_id in [
        'id="top-chrome-wrapper"',
        'id="top-chrome-spacer"',
        'id="study-inline-controls"',
        'id="toggle-filters-drawer-btn"',
        'id="drawer-filter-all-btn"',
        'id="drawer-filter-special-btn"',
    ]:
        assert ctrl_id in content
    assert "vocab-header-collapse" not in content
    assert "vocab-restore-chrome-pill" not in content
    assert "ensureDocumentsLoaded" in content


def test_vocab_usage_meta_batch_and_persistence(client):
    """Verifies /api/vocab/usage-meta/batch stores usage_meta in SQLite and persists across reloads."""
    import uuid
    from unittest.mock import patch

    unique_word = f"Badezimmer_{uuid.uuid4().hex[:6]}"
    add_res = client.post("/api/vocab/add-from-clipboard", json={
        "text": unique_word,
        "arabic": "الحمام",
        "is_special": False,
    })
    assert add_res.status_code == 200
    word_obj = add_res.json()["word"]
    doc_id = word_obj["document_id"]
    wid = word_obj["id"]

    # Force re-enrichment test on batch endpoint by clearing usage_meta_json first
    from app.db import get_db
    with get_db() as conn:
        conn.execute("UPDATE vocabulary_words SET usage_meta_json = '' WHERE id = ?", (wid,))

    mocked_results = {
        wid: {
            "usage_schema_version": 7,
            "frequency": "daily",
            "context": "street",
            "headword_usage_pct": 95,
            "spoken_note": "كلمة يومية أساسية لوصف الغرف بالمنزل",
            "headword_pos": "noun",
            "quick_example": "Unser Wohnzimmer ist sehr hell.",
            "quick_example_ar": "غرفة معيشتنا مضيئة جداً.",
            "street_mode": "original_is_natural",
            "street_alternative": None,
            "street_alt_pos": None,
            "street_alt_meaning_ar": None,
            "street_alt_grammar": None,
            "street_alt_preposition": None,
            "street_usage_pct": None,
            "work_vs_street": None,
            "meaning_scope_warning_ar": None,
            "pos_shift_note_ar": None,
            "street_example": None,
            "street_example_ar": None,
        }
    }
    # Verify enrich_usage_batch_ai prompt formats cleanly without KeyError/ValueError on braces
    import json
    from types import SimpleNamespace
    import app.services.usage_analyzer as ua_mod
    fake_resp = SimpleNamespace(text=json.dumps({
        "items": [{
            "id": wid,
            "frequency": "daily",
            "context": "street",
            "headword_usage_pct": 95,
            "spoken_note": "كلمة يومية أساسية لوصف الغرف بالمنزل",
            "headword_pos": "noun",
            "quick_example": "Unser Wohnzimmer ist sehr hell.",
            "quick_example_ar": "غرفة معيشتنا مضيئة جداً.",
            "street_mode": "original_is_natural",
        }]
    }))
    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: fake_resp))
    with patch("app.services.usage_analyzer.GEMINI_API_KEY", "dummy-key"), \
         patch("google.genai.Client", return_value=fake_client):
        ai_res = ua_mod.enrich_usage_batch_ai([{"id": wid, "word": "Wohnzimmer", "arabic": "غرفة المعيشة"}])
    assert wid in ai_res
    assert ai_res[wid]["usage_schema_version"] == 7

    with patch("app.services.usage_analyzer.enrich_usage_batch_ai", return_value=mocked_results):
        batch_res = client.post("/api/vocab/usage-meta/batch", json={
            "word_ids": [wid]
        })
    assert batch_res.status_code == 200
    usage_map = batch_res.json()["usage_map"]
    assert usage_map[str(wid)]["frequency"] == "daily"
    assert usage_map[str(wid)]["usage_schema_version"] == 7
    assert usage_map[str(wid)]["street_mode"] == "original_is_natural"
    assert usage_map[str(wid)]["quick_example"] == "Unser Wohnzimmer ist sehr hell."

    # Verify failed AI batch ({}) NEVER overwrites valid existing SQLite data with dummy fallbacks
    with patch("app.services.usage_analyzer.enrich_usage_batch_ai", return_value={}):
        empty_res = client.post("/api/vocab/usage-meta/batch", json={"word_ids": [wid]})
        assert empty_res.status_code == 200
        assert empty_res.json()["usage_map"][str(wid)]["spoken_note"] == "كلمة يومية أساسية لوصف الغرف بالمنزل"

    # Verify Schema v7 rules: strict 1-to-1 POS Lock, same-sentence drop-in validation, localize accusative/dative
    from app.services.usage_analyzer import (
        is_clean_same_sentence_swap,
        is_usage_meta_valid_v6,
        normalize_usage_meta,
        sanitize_street_alternative,
    )
    from app.services.preposition_analyzer import _clean_tip
    assert sanitize_street_alternative("abجات erledigen", "abarbeiten") is None
    assert sanitize_street_alternative("abdichten", "ab/dichten") is None
    assert sanitize_street_alternative("Summen", "das Summen") is None
    assert sanitize_street_alternative("mir steht ... zu", "Anspruch haben auf + AKK", "phrase", "verb") is None
    assert sanitize_street_alternative("sieht gut aus", "ansprechend", "adjective", "verb") is None
    assert sanitize_street_alternative("ich melde mich ab", "die Abmeldung", "noun", "verb") is None
    assert sanitize_street_alternative("es kurz machen", "ab/kürzen", "verb", "verb") == "es kurz machen"
    assert sanitize_street_alternative("lange", "ausgiebig", "adjective", "adjective") == "lange"
    assert "Anspruch haben" in _clean_tip("قاعدة سريعة: التعبيرspruch haben يتطلب auf.", [{"preposition": "auf", "case_short": "+A"}])

    # Same-sentence drop-in swap validation (#76 ausgiebig, #77 aus/helfen +, #78 der Auslauf)
    assert is_clean_same_sentence_swap(
        "Wir haben das Thema ausgiebig diskutiert.",
        "Wir haben das Thema lange diskutiert.",
        headword="ausgiebig",
        alt_word="lange",
    )
    assert not is_clean_same_sentence_swap(
        "Wir haben das Thema ausgiebig diskutiert.",
        "Wir haben lange darüber gesprochen.",
        headword="ausgiebig",
        alt_word="lange",
    )
    assert is_clean_same_sentence_swap(
        "Kannst du mir heute im Büro kurz aushelfen?",
        "Kannst du mir heute im Büro kurz helfen?",
        headword="aus/helfen +",
        alt_word="helfen",
    )
    assert not is_clean_same_sentence_swap(
        "Kannst du mir heute im Büro kurz aushelfen?",
        "Kannst du mir kurz helfen?",
        headword="aus/helfen +",
        alt_word="helfen",
    )
    assert is_clean_same_sentence_swap(
        "Der Hund braucht täglich viel Auslauf.",
        "Der Hund braucht täglich viel Bewegung.",
        headword="der Auslauf",
        alt_word="die Bewegung",
    )

    # Dummy fallback note or missing quick_example MUST be rejected cleanly (None)
    assert normalize_usage_meta({
        "frequency": "medium",
        "context": "work",
        "spoken_note": "مفردة شائعة في الحياة اليومية.",
        "headword_pos": "adjective",
        "quick_example": "Der Vertrag ist abgeschlossen.",
        "quick_example_ar": "العقد مكتمل.",
        "street_mode": "original_is_natural",
    }, word="abgeschlossen") is None
    assert normalize_usage_meta({
        "frequency": "daily",
        "context": "street",
        "spoken_note": "كلمة يومية للسفر.",
        "headword_pos": "noun",
        "street_mode": "original_is_natural",
    }, word="Abreise") is None

    # original_is_natural drops forced alternative & keeps localized quick_example
    nat_norm = normalize_usage_meta({
        "frequency": "daily",
        "context": "street",
        "headword_usage_pct": 90,
        "spoken_note": "كلمة يومية طبيعية للسفر والمغادرة.",
        "headword_pos": "noun",
        "quick_example": "Unsere Abreise ist morgen früh.",
        "quick_example_ar": "مغادرتنا غداً صباحاً.",
        "street_mode": "original_is_natural",
        "street_alternative": "losfahren / Abflug",
        "street_usage_pct": 40,
    }, word="Abreise")
    assert nat_norm is not None
    assert nat_norm["usage_schema_version"] == 7
    assert nat_norm["street_mode"] == "original_is_natural"
    assert nat_norm["street_alternative"] is None
    assert is_usage_meta_valid_v6(nat_norm, "Abreise")
    nat_missing_pct = {**nat_norm, "headword_usage_pct": None}
    assert not is_usage_meta_valid_v6(nat_missing_pct, "Abreise")

    # street_preferred with < 70% auto-downgrades to both_fine, localizes accusative & strips duplicate تنبيه:
    both_norm = normalize_usage_meta({
        "frequency": "medium",
        "context": "street",
        "headword_usage_pct": 55,
        "spoken_note": "حرية الحركة أو خروج الحيوان للعب.",
        "headword_pos": "noun",
        "quick_example": "Der Hund braucht täglich viel Auslauf.",
        "quick_example_ar": "الكلب يحتاج يومياً لحركة كثيرة بالخارج.",
        "street_mode": "street_preferred",
        "street_alternative": "die Bewegung",
        "street_alt_pos": "noun",
        "street_alt_meaning_ar": "الحركة",
        "street_alt_grammar": "يحتاج مفعول به accusative بدون حرف جر",
        "street_alt_preposition": None,
        "street_usage_pct": 60,
        "work_vs_street": {
            "work_use_ar": "في وصفات تربية الحيوانات والتقارير.",
            "street_use_ar": "في الكلام اليومي عن الحركة والمشي.",
        },
        "meaning_scope_warning_ar": "تنبيه: تنبيه: للحركة الجسدية بالخارج.",
        "street_example": "Der Hund braucht täglich viel Bewegung.",
        "street_example_ar": "الكلب يحتاج يومياً لحركة كثيرة.",
    }, word="der Auslauf")
    assert both_norm is not None
    assert both_norm["usage_schema_version"] == 7
    assert both_norm["street_mode"] == "both_fine"
    assert both_norm["street_usage_pct"] == 60
    assert both_norm["pos_shift_note_ar"] is None
    assert "accusative" not in (both_norm["street_alt_grammar"] or "").lower()
    assert "(+A)" in (both_norm["street_alt_grammar"] or "")
    assert not (both_norm["meaning_scope_warning_ar"] or "").startswith("تنبيه")
    assert is_usage_meta_valid_v6(both_norm, "der Auslauf")

    # Cross-POS switch (phrase -> verb) is strictly rejected & downgraded cleanly to original_is_natural
    cross_rejected = normalize_usage_meta({
        "frequency": "medium",
        "context": "work",
        "headword_usage_pct": 65,
        "spoken_note": "تعبير رسمي للمطالبة بحق قانوني.",
        "headword_pos": "phrase",
        "quick_example": "Sie haben Anspruch auf Urlaub.",
        "quick_example_ar": "لديك الحق في إجازة.",
        "street_mode": "street_preferred",
        "street_alternative": "zustehen",
        "street_alt_pos": "verb",
        "street_alt_meaning_ar": "يستحق / من حقه",
        "street_alt_grammar": "بدون حرف جر (+D)",
        "street_alt_preposition": None,
        "street_usage_pct": 85,
        "work_vs_street": {
            "work_use_ar": "في العقود ومراسلات الموارد البشرية للحقوق.",
            "street_use_ar": "في الكلام اليومي عن حقك في إجازة.",
        },
        "pos_shift_note_ar": "تحوّل من phrase إلى verb",
        "street_example": "Mir steht mehr Urlaub zu.",
        "street_example_ar": "يحق لي إجازة أكثر.",
    }, word="Anspruch haben auf + AKK")
    assert cross_rejected is not None
    assert cross_rejected["street_mode"] == "original_is_natural"
    assert cross_rejected["street_alternative"] is None
    assert cross_rejected["pos_shift_note_ar"] is None
    assert is_usage_meta_valid_v6(cross_rejected, "Anspruch haben auf + AKK")

    # Bad whole-sentence rewrite cleanly rejected to original_is_natural
    bad_rewrite = normalize_usage_meta({
        "frequency": "medium",
        "context": "work",
        "spoken_note": "بشكل مفصل ومستفيض.",
        "headword_pos": "adjective",
        "quick_example": "Wir haben das Thema ausgiebig diskutiert.",
        "quick_example_ar": "ناقشنا الموضوع باستفاضة.",
        "street_mode": "street_preferred",
        "street_alternative": "lange",
        "street_alt_pos": "adjective",
        "street_alt_meaning_ar": "طويلاً",
        "street_usage_pct": 85,
        "work_vs_street": {
            "work_use_ar": "في النقاشات الرسمية.",
            "street_use_ar": "في الكلام اليومي.",
        },
        "street_example": "Wir haben lange darüber gesprochen.",
        "street_example_ar": "تحدثنا عن ذلك طويلاً.",
    }, word="ausgiebig")
    assert bad_rewrite is not None
    assert bad_rewrite["street_mode"] == "original_is_natural"
    assert bad_rewrite["street_alternative"] is None

    # Embedded German sentence inside street_use_ar cleanly rejected to original_is_natural
    embedded_de = normalize_usage_meta({
        "frequency": "medium",
        "context": "work",
        "spoken_note": "بمعنى متاح عبر الإنترنت.",
        "headword_pos": "adjective",
        "quick_example": "Die Daten sind jederzeit abrufbar.",
        "quick_example_ar": "البيانات متاحة في أي وقت.",
        "street_mode": "street_preferred",
        "street_alternative": "verfügbar",
        "street_alt_pos": "adjective",
        "street_alt_meaning_ar": "متوفر",
        "street_alt_grammar": "صفة",
        "street_usage_pct": 80,
        "work_vs_street": {
            "work_use_ar": "للملفات أو المعلومات الرقمية المتاحة للطلب.",
            "street_use_ar": "يقول الألمان في الشارع: Das Dokument ist jetzt da oder online.",
        },
        "street_example": "Die Daten sind jederzeit verfügbar.",
        "street_example_ar": "البيانات متوفرة في أي وقت.",
    }, word="abrufbar")
    assert embedded_de is not None
    assert embedded_de["street_mode"] == "original_is_natural"
    assert embedded_de["street_alternative"] is None

    # Ban literal '/' inside German example sentences (separable verbs like ab/weichen) & fake formal street labels ('differieren')
    assert sanitize_street_alternative("differieren", "ab/weichen", "verb", "verb") is None
    slash_bad = normalize_usage_meta({
        "frequency": "daily",
        "context": "work",
        "spoken_note": "بمعنى ينحرف أو يختلف عن المعيار.",
        "headword_pos": "verb",
        "quick_example": "Die Ergebnisse ab/weichen stark von der Norm.",
        "quick_example_ar": "النتائج تختلف كثيراً عن المعيار.",
        "street_mode": "original_is_natural",
    }, word="ab/weichen")
    assert slash_bad is None
    slash_good = normalize_usage_meta({
        "frequency": "daily",
        "context": "work",
        "headword_usage_pct": 85,
        "spoken_note": "بمعنى ينحرف أو يختلف عن المعيار.",
        "headword_pos": "verb",
        "quick_example": "Die Ergebnisse weichen stark von der Norm ab.",
        "quick_example_ar": "النتائج تختلف بقوة عن المعيار.",
        "street_mode": "street_preferred",
        "street_alternative": "sich unterscheiden",
        "street_alt_pos": "verb",
        "street_alt_meaning_ar": "يختلف",
        "street_alt_grammar": "فعل انعكاسي + von (+D)",
        "street_usage_pct": 85,
        "work_vs_street": {
            "work_use_ar": "في التقارير والأبحاث والبيانات الرسمية.",
            "street_use_ar": "في الكلام اليومي عن الاختلافات.",
        },
        "street_example": "Die Ergebnisse unterscheiden sich stark von der Norm.",
        "street_example_ar": "النتائج تختلف كثيراً عن المعيار.",
    }, word="ab/weichen")
    assert slash_good is not None
    assert slash_good["street_alternative"] == "sich unterscheiden"
    assert is_usage_meta_valid_v6(slash_good, "ab/weichen")

    doc_res = client.get(f"/api/documents/{doc_id}/words")
    assert doc_res.status_code == 200
    words = doc_res.json()["words"]
    target = next(w for w in words if w["id"] == wid)
    assert target["usage_meta"]["frequency"] == "daily"
    assert target["usage_meta"]["context"] == "street"
    assert target["usage_meta"]["usage_schema_version"] == 7


def test_vocab_gender_highlighter_and_v23_assets(client):
    """Ensures ultra-compact cards, infinite scroll (20/batch), click-only tools drawer, headword arrow, and v43 assets are present."""
    from pathlib import Path
    index_path = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"
    content = index_path.read_text(encoding="utf-8")

    for token in [
        "Vocab Tutor (v49)",
        ">v49</span>",
        "const INFINITE_BATCH_SIZE = 20;",
        "vocab-scroll-sentinel",
        "vocab-scroll-footer",
        "IntersectionObserver",
        "appendNextBatch",
        "headword-arrow",
        "user-select: none",
        "القائمة والفلاتر",
        "study-word-count-pill",
        "toggle-filters-drawer-btn",
        "study-tools-drawer",
        "content-visibility: auto;",
        "contain-intrinsic-size: 190px;",
        "renderUnifiedSubstitutesHTML",
        "renderUsageTopPillHTML",
        "🔁 تركب هنا",
        "alt-syn-row",
        "hero-ar-meaning",
        "card-meta-bar",
        "max-w-[780px] mx-auto grid grid-cols-1 gap-2",
        "☰ طولي",
        "⊞ شبكي",
        "vocab_tutor_card_layout_v3",
        "flex-direction: column",
        "overflow-wrap: anywhere",
        "RATE_LIMIT_CLEAN_AR",
        "data-retry-assistant-q",
        "data-retry-deep-q",
        ".syn-chip",
        ".syn-meaning-ar",
        ".syn-swap-btn",
        ".syn-other-ctx-pill",
        ".syn-pct-high",
        ".syn-reg-street",
        ".syn-reg-work",
        ".syn-reg-both",
        ".syn-diff-popover",
        "⚠️ لسياق تاني",
        "⚠️ لسياق آخر",
        "data-syn-swap-word",
        "renderSynonymChipsListHTML",
        "enqueueMissingSynonymEnrichment",
        "/api/vocab/synonym-meta/batch",
        "🗣️ في الشارع أكتر",
        "⚖️ الاتنين شغالين",
        "💼 العمل:",
        "🗣️ الشارع:",
        "فرق المعنى:",
        "starter-ex-box",
        "renderStarterExampleHTML",
        "isUsageMetaV6Complete",
        "usage-pos-shift-inline",
        "usage-street-box",
        "usage-alt-meaning",
        "usage-alt-grammar",
        "usage-street-why-sit",
        "usage-work-label",
        "usage-scope-warn",
        "formatMixedArabicHTML",
        "usage-pos-badge",
        "usage-street-ex-row",
        "cleanSpokenStreetAlt",
        ".gender-der",
        ".gender-das",
        ".gender-die",
        "#dbeafe",
        "#bbf7d0",
        "#14532d",
        "#4ade80",
        "#ffe4e6",
        "highlightGermanGendersHtml",
        "renderUsageMetaHTML",
        "renderPrepositionMetaHTML",
        "renderDeepExplainBodyHTML",
        ".prep-guide-box",
        ".prep-mode-direct",
        ".prep-mode-hybrid",
        ".prep-mode-required",
        ".btn-explain-deeper",
        ".deep-ask-form",
        "if (mode === 'direct_only' || !hasPrep) return '';",
        "⚠️ يحتاج حرف جر ثابت",
        "🔗 حرف جر شائع",
        "#f7f1eb",
        "#f5f0ff",
        "#6d28d9",
        "#fff2e6",
        "#c2410c",
        "#1e293b",
        'data-toggle-special="${item.id}"',
        'data-toggle-learned="${item.id}"',
        'data-status="special"',
        'data-status="prep"',
        'id="filter-special-count"',
        'id="filter-prep-count"',
    ]:
        assert token in content, f"Missing expected v43 asset token: {token}"

    for removed_token in [
        "vocab-pagination-top",
        "vocab-load-more-bar",
        "enrich-visible-btn",
        "toggle-all-examples-btn",
        "reset-progress-btn",
        'id="rate-select"',
        "syn-coverage-badge",
        "filter-unlearned-count",
        "der (أزرق)",
        "setupScrollCollapseChrome",
        "vocab-header-collapse",
    ]:
        assert removed_token not in content, f"Removed UI/auto-drop token still present: {removed_token}"

    assert "#FFF7ED" not in content and "#EA580C" not in content
    assert "✅ تُستخدم مباشرة بدون حرف جر" not in content
    assert "✓ تُستخدم مباشرة بدون حرف جر" not in content
    assert 'data-toggle-review="${item.id}"' not in content, "Review button must be removed from card/table UI"
    assert "font-german truncate\">${escapeHTML(item.perfekt)}" not in content
    assert "font-german truncate\">${escapeHTML(item.praeteritum)}" not in content
    assert "group-hover:text-sky-700 transition truncate block" not in content


def test_word_special_two_way_endpoints_and_slash_sync(client):
    """Verifies /api/words/{id}/special and /api/vocab/sync-special persist and match ab/brennen <-> abbrennen."""
    import uuid
    from app.db import get_db

    suffix = uuid.uuid4().hex[:6]
    clip_word = f"ab/brennen_{suffix}"
    slashless = f"abbrennen_{suffix}"

    add_res = client.post("/api/vocab/add-from-clipboard", json={
        "text": clip_word,
        "arabic": "يحترق",
        "is_special": False,
    })
    assert add_res.status_code == 200
    word_obj = add_res.json()["word"]
    wid = word_obj["id"]

    try:
        # 1. Toggle ON via /api/words/{id}/special
        r1 = client.post(f"/api/words/{wid}/special?state=true")
        assert r1.status_code == 200
        assert r1.json()["is_special"] is True

        # 2. Sync OFF via /api/vocab/sync-special using slashless spelling
        r2 = client.post("/api/vocab/sync-special", json={"text": slashless, "is_special": False})
        assert r2.status_code == 200
        assert r2.json()["updated"] >= 1

        with get_db() as conn:
            row = conn.execute("SELECT is_special FROM vocabulary_words WHERE id = ?", (wid,)).fetchone()
            assert bool(row["is_special"]) is False

        # 3. Sync ON via /api/vocab/sync-special
        r3 = client.post("/api/vocab/sync-special", json={"text": slashless, "is_special": True})
        assert r3.status_code == 200
        with get_db() as conn:
            row = conn.execute("SELECT is_special FROM vocabulary_words WHERE id = ?", (wid,)).fetchone()
            assert bool(row["is_special"]) is True
    finally:
        with get_db() as conn:
            conn.execute("DELETE FROM vocabulary_words WHERE id = ?", (wid,))



def test_vocab_preposition_meta_batch_and_strict_accuracy(client):
    """Verifies /api/vocab/preposition-meta/batch enforces strict fixed-preposition accuracy and SQLite persistence."""
    import uuid
    from app.db import get_db

    # Use curated entries + direct-object/noun check (no false positives)
    from app.services.preposition_analyzer import enrich_preposition_batch_ai, normalize_preposition_meta
    res_check = enrich_preposition_batch_ai([
        {"id": 1, "word": "sich freuen", "arabic": "يفرح"},
        {"id": 2, "word": "die Angst", "arabic": "الخوف"},
        {"id": 3, "word": "abschließen", "arabic": "يُنهي"},
        {"id": 4, "word": "abarbeiten", "arabic": "ينجز عملاً"},
        {"id": 5, "word": "der Tisch", "arabic": "الطاولة"},
        {"id": 6, "word": "aus/setzen", "arabic": "يوقف مؤقتاً / ينتقد"},
        {"id": 7, "word": "sich aus/setzen", "arabic": "يعرّض نفسه لخطر"},
    ])
    assert res_check[1]["schema_version"] == 3
    assert res_check[1]["usage_mode"] == "required_prep"
    assert res_check[1]["has_preposition"] is True
    preps_1 = {x["preposition"]: x["case_short"] for x in res_check[1]["items"]}
    assert preps_1["auf"] == "+A" and preps_1["über"] == "+A"

    assert res_check[2]["schema_version"] == 3
    assert res_check[2]["usage_mode"] == "direct_plus_common_prep"
    assert res_check[2]["has_preposition"] is True
    assert res_check[2]["items"][0]["preposition"] == "vor"
    assert res_check[2]["items"][0]["case_short"] == "+D"

    assert res_check[3]["schema_version"] == 3
    assert res_check[3]["usage_mode"] == "direct_plus_common_prep"
    assert res_check[3]["direct_pattern"]
    assert res_check[3]["direct_example"]
    assert res_check[3]["direct_example_ar"]
    assert res_check[3]["items"][0]["preposition"] == "mit"
    assert res_check[3]["items"][0]["strength"] == "common"

    assert res_check[4]["schema_version"] == 3
    assert res_check[4]["usage_mode"] == "direct_only"
    assert res_check[4]["has_preposition"] is False
    assert res_check[4]["direct_pattern"]
    assert res_check[4]["direct_note_ar"]

    assert res_check[5]["schema_version"] == 3
    assert res_check[5]["usage_mode"] == "direct_only"
    assert res_check[5]["pos"] == "noun"
    assert res_check[5]["has_preposition"] is False

    # Bug fixes: aus/setzen & sich aus/setzen & ohne blocking
    assert res_check[6]["schema_version"] == 3
    assert res_check[6]["usage_mode"] == "direct_plus_common_prep"
    assert [x["preposition"] for x in res_check[6]["items"]] == ["an"]
    assert res_check[6]["items"][0]["formula"] == "etwas an (+D) auszusetzen haben"
    assert "Die Bank setzt die Zahlung" in res_check[6]["direct_example"]
    assert res_check[6]["items"][0]["mini_example_ar"]

    assert res_check[7]["schema_version"] == 3
    assert res_check[7]["is_reflexive"] is True
    assert res_check[7]["usage_mode"] == "direct_only"
    assert "حرف جر انعكاسي" not in res_check[7]["direct_note_ar"]
    assert "etwas / jemanden sich" not in res_check[7]["direct_pattern"]
    assert "setzt sich" in res_check[7]["direct_example"]

    # Explicit guard: AI returning 'ohne' must be stripped cleanly & ZERO lazy fallbacks
    assert "Dativ" in res_check[7]["direct_note_ar"] and "لـ" in res_check[7]["direct_note_ar"]
    fake_ohne = normalize_preposition_meta({
        "usage_mode": "direct_only",
        "direct_pattern": "etwas (+A) testen",
        "direct_note_ar": "يأخذ مفعولاً مباشراً بدون حرف جر.",
        "direct_example": "Wir testen das neue System.",
        "direct_example_ar": "نحن نختبر النظام الجديد.",
        "items": [{"preposition": "ohne", "case": "Akkusativ", "case_short": "+A", "mini_example": "Test.", "mini_example_ar": "اختبار"}],
    }, word="testenxyz", arabic="يختبر")
    assert fake_ohne is not None
    assert fake_ohne["items"] == []
    assert fake_ohne["has_preposition"] is False
    assert normalize_preposition_meta({}, word="unknownxyz", arabic="مجهول") is None
    from unittest.mock import patch
    with patch("app.services.preposition_analyzer.GEMINI_API_KEY", ""):
        no_key_res = enrich_preposition_batch_ai([{"id": 999, "word": "unknownxyz", "arabic": "مجهول"}])
        assert 999 not in no_key_res

    # Verify batch endpoint + Explain Deeper permanent caching in DB
    add_res = client.post("/api/vocab/add-from-clipboard", json={
        "text": f"warten_{uuid.uuid4().hex[:5]}",
        "arabic": "ينتظر",
        "is_special": False,
    })
    assert add_res.status_code == 200
    wid = add_res.json()["word"]["id"]
    doc_id = add_res.json()["word"]["document_id"]
    try:
        with get_db() as conn:
            conn.execute("UPDATE vocabulary_words SET word = 'sich freuen', preposition_meta_json = '' WHERE id = ?", (wid,))
        batch_res = client.post("/api/vocab/preposition-meta/batch", json={"word_ids": [wid]})
        assert batch_res.status_code == 200
        pm = batch_res.json()["preposition_map"][str(wid)]
        assert pm["schema_version"] == 3
        assert pm["has_preposition"] is True
        assert pm["items"][0]["preposition"] == "auf"

        words_res = client.get(f"/api/documents/{doc_id}/words")
        target = next(w for w in words_res.json()["words"] if w["id"] == wid)
        assert target["preposition_meta"]["has_preposition"] is True
        assert target["preposition_meta"]["pattern_tip_ar"].startswith("💡")

        mocked_deep = {
            "summary_ar": "شرح الفرق بين auf و über",
            "meanings": [{"title_ar": "للمستقبل", "pattern": "sich freuen auf (+A)", "example_de": "Ich freue mich auf morgen.", "example_ar": "أتطلع للغد."}],
            "reflexive_note_ar": "الفعل انعكاسي مع sich",
            "common_mistake_ar": "لا تخلط بين auf للمستقبل وüber للحاضر",
        }
        with patch("app.services.preposition_analyzer.generate_deep_explain", return_value=mocked_deep):
            ed1 = client.post(f"/api/words/{wid}/explain-deeper")
        assert ed1.status_code == 200
        assert ed1.json()["cached"] is False
        ed2 = client.post(f"/api/words/{wid}/explain-deeper")
        assert ed2.status_code == 200
        assert ed2.json()["cached"] is True
        assert ed2.json()["deep_explain"]["summary_ar"] == "شرح الفرق بين auf و über"
    finally:
        with get_db() as conn:
            conn.execute("DELETE FROM vocabulary_words WHERE id = ?", (wid,))



def test_rare_word_street_alt_and_synonym_meta_accuracy(client):
    """Verifies Schema v7 anti-stuffing on rare words + Synonym Schema v2 (meaning_ar, POS lock, same-sentence swap) & persistence."""
    import json
    import uuid
    from unittest.mock import patch
    from app.db import get_db
    from app.services.usage_analyzer import is_usage_meta_valid_v6, normalize_usage_meta
    from app.services.synonym_analyzer import (
        enrich_synonym_batch_ai,
        is_synonym_meta_valid,
        normalize_synonym_meta_list,
    )

    # 1. Anti-stuffing: rare word without a clean same-POS drop-in cleanly allows original_is_natural
    rare_no_alt = normalize_usage_meta({
        "frequency": "rare",
        "context": "technical",
        "headword_usage_pct": 18,
        "spoken_note": "يصف الزيوت العطرية النقية.",
        "headword_pos": "adjective",
        "quick_example": "Ätherische Öle helfen oft bei Erkältung.",
        "quick_example_ar": "الزيوت العطرية تساعد غالباً عند نزلات البرد.",
        "street_mode": "original_is_natural",
        "street_alternative": None,
    }, word="ätherisch", arabic="عطري / طيار")
    assert rare_no_alt is not None
    assert rare_no_alt["usage_schema_version"] == 7
    assert rare_no_alt["street_mode"] == "original_is_natural"
    assert is_usage_meta_valid_v6(rare_no_alt, word="ätherisch")

    # Rare word WITH valid same-POS drop-in + same-sentence swap passes cleanly
    rare_with_alt = normalize_usage_meta({
        "frequency": "rare",
        "context": "technical",
        "headword_usage_pct": 15,
        "spoken_note": "صفة رسمية أو علمية للزيوت المتبخرة.",
        "headword_pos": "adjective",
        "quick_example": "Ätherische Öle riechen sehr stark.",
        "quick_example_ar": "الزيوت العطرية رائحتها قوية جداً.",
        "street_mode": "street_preferred",
        "street_alternative": "duftend",
        "street_alt_pos": "adjective",
        "street_alt_meaning_ar": "عَطِر / ذو رائحة",
        "street_alt_grammar": "صفة قبل الاسم",
        "street_usage_pct": 85,
        "work_vs_street": {
            "work_use_ar": "في الطب البديل، الكيمياء، وتسمية المنتجات الرسمية.",
            "street_use_ar": "لوصف الرائحة العطرة في الكلام اليومي.",
        },
        "meaning_scope_warning_ar": "في المتاجر يُقال ätherische Öle كاسم ثابت للزيت نفسه.",
        "street_example": "Duftende Öle riechen sehr stark.",
        "street_example_ar": "الزيوت العطرة رائحتها قوية جداً.",
    }, word="ätherisch", arabic="عطري")
    assert rare_with_alt is not None
    assert rare_with_alt["street_mode"] == "street_preferred"
    assert rare_with_alt["street_alternative"] == "duftend"
    assert is_usage_meta_valid_v6(rare_with_alt, "ätherisch")

    # 2. Synonym Meta v2 normalization: meaning_ar + same_pos + same-sentence swap test (#76 ausgiebig)
    expected = ["ausführlich", "reichlich", "gründlich"]
    valid_syn = normalize_synonym_meta_list(
        [
            {
                "word": "ausführlich",
                "meaning_ar": "بالتفصيل",
                "pos": "adjective",
                "same_pos": True,
                "match_pct": 85,
                "register": "work",
                "fits_main_sentence": True,
                "swapped_example": "Wir haben das Thema ausführlich diskutiert.",
                "swapped_example_ar": "ناقشنا الموضوع بالتفصيل.",
                "diff_ar": "تُركز على الشرح والتفصيل الكامل في الكلام أو الكتابة.",
            },
            {
                "word": "reichlich",
                "meaning_ar": "بوفرة / بكثرة",
                "pos": "adjective",
                "same_pos": True,
                "match_pct": 55,
                "register": "both",
                "fits_main_sentence": True,  # Lies: rewritten unrelated sentence MUST be rejected to False!
                "swapped_example": "Es gibt reichlich Essen.",
                "swapped_example_ar": "يوجد طعام بوفرة.",
                "diff_ar": "تُستخدم للكميات والوقت والطعام ولا تناسب سياق النقاش.",
            },
            {
                "word": "gründlich",
                "meaning_ar": "بعمق وإتقان",
                "pos": "adjective",
                "same_pos": True,
                "match_pct": 80,
                "register": "both",
                "fits_main_sentence": True,
                "swapped_example": "Wir haben das Thema gründlich diskutiert.",
                "swapped_example_ar": "ناقشنا الموضوع بعمق.",
                "diff_ar": "تدل على فحص ومناقشة التفاصيل بدقة تامة.",
            },
        ],
        expected,
        headword="ausgiebig",
        headword_pos="adjective",
        quick_example="Wir haben das Thema ausgiebig diskutiert.",
    )
    assert valid_syn is not None
    assert valid_syn[0]["schema_version"] == 3
    assert valid_syn[0]["meaning_ar"] == "بالتفصيل"
    assert valid_syn[0]["register_label_ar"] == "عمل"
    assert valid_syn[0]["fits_main_sentence"] is True
    assert valid_syn[1]["fits_main_sentence"] is False
    assert valid_syn[1]["swapped_example"] is None
    assert valid_syn[2]["fits_main_sentence"] is True
    assert is_synonym_meta_valid(
        valid_syn, expected, headword="ausgiebig", headword_pos="adjective", quick_example="Wir haben das Thema ausgiebig diskutiert."
    )

    # Missing meaning_ar or diff_ar MUST be rejected
    missing_diff = normalize_synonym_meta_list(
        [
            {"word": "ausführlich", "meaning_ar": "بالتفصيل", "pos": "adjective", "same_pos": True, "match_pct": 85, "register": "work", "fits_main_sentence": False, "diff_ar": None},
            {"word": "reichlich", "meaning_ar": "بوفرة", "pos": "adjective", "same_pos": True, "match_pct": 55, "register": "both", "fits_main_sentence": False, "diff_ar": "للكميات"},
            {"word": "gründlich", "meaning_ar": "بعمق", "pos": "adjective", "same_pos": True, "match_pct": 80, "register": "both", "fits_main_sentence": False, "diff_ar": "بدقة"},
        ],
        expected,
        headword="ausgiebig",
        headword_pos="adjective",
        quick_example="Wir haben das Thema ausgiebig diskutiert.",
    )
    assert missing_diff is None

    # Zero dummy fallback when GEMINI_API_KEY missing
    with patch("app.services.synonym_analyzer.GEMINI_API_KEY", ""):
        assert enrich_synonym_batch_ai([{"id": 1, "word": "ausgiebig", "arabic": "بإسهاب", "synonyms": expected}]) == {}

    # 3. End-to-end DB + /api/vocab/synonym-meta/batch persistence
    add_res = client.post("/api/vocab/add-from-clipboard", json={
        "text": f"ausgiebig_{uuid.uuid4().hex[:5]}",
        "arabic": "بإسهاب",
        "is_special": False,
    })
    assert add_res.status_code == 200
    wid = add_res.json()["word"]["id"]
    doc_id = add_res.json()["word"]["document_id"]
    try:
        v7_usage = {
            "usage_schema_version": 7,
            "frequency": "medium",
            "context": "work",
            "spoken_note": "بشكل مفصل ومطوّل.",
            "headword_pos": "adjective",
            "quick_example": "Wir haben das Thema ausgiebig diskutiert.",
            "quick_example_ar": "ناقشنا الموضوع باستفاضة.",
            "street_mode": "original_is_natural",
        }
        with get_db() as conn:
            conn.execute(
                "UPDATE vocabulary_words SET synonym = ?, synonym_list_json = ?, synonym_meta_json = '', usage_meta_json = ? WHERE id = ?",
                (", ".join(expected), json.dumps(expected, ensure_ascii=False), json.dumps(v7_usage, ensure_ascii=False), wid),
            )
        mocked_map = {wid: valid_syn}
        with patch("app.services.synonym_analyzer.enrich_synonym_batch_ai", return_value=mocked_map):
            bres = client.post("/api/vocab/synonym-meta/batch", json={"word_ids": [wid]})
        assert bres.status_code == 200
        returned = bres.json()["synonym_map"][str(wid)]
        assert len(returned) == 3
        assert returned[0]["meaning_ar"] == "بالتفصيل"
        assert returned[0]["fits_main_sentence"] is True
        assert returned[1]["fits_main_sentence"] is False

        # Verify cached read on GET /api/documents/{doc_id}/words without hitting AI
        wres = client.get(f"/api/documents/{doc_id}/words")
        assert wres.status_code == 200
        item = next(x for x in wres.json()["words"] if x["id"] == wid)
        assert item["synonym_meta"] is not None
        assert item["synonym_meta"][0]["word"] == "ausführlich"
        assert item["synonym_meta"][0]["meaning_ar"] == "بالتفصيل"
    finally:
        with get_db() as conn:
            conn.execute("DELETE FROM vocabulary_words WHERE id = ?", (wid,))


def test_gemini_key_rotation_cooldown_and_live_priority(client):
    """Verifies multi-key parsing, instant 429 cooldown rotation, live priority deferral, and no missing-key leaks."""
    import os
    from types import SimpleNamespace
    from unittest.mock import patch
    from app.services.gemini_keys import (
        GeminiRateLimitError,
        clear_cooldowns,
        generate_with_key_rotation,
        is_live_priority_active,
        live_request_guard,
        parse_configured_keys,
    )

    clear_cooldowns()
    try:
        assert parse_configured_keys("") == []
        with patch.dict(os.environ, {"GEMINI_API_KEYS": "k_env_1,k_env_2,k_env_1", "GEMINI_API_KEY": "k_env_0"}, clear=False):
            keys = parse_configured_keys()
            assert keys == ["k_env_1", "k_env_2", "k_env_0"]

        calls = []

        def fake_client_factory(api_key):
            class _Models:
                def generate_content(self, model, contents, config):
                    calls.append((api_key, model))
                    if api_key == "key1":
                        raise Exception("429 RESOURCE_EXHAUSTED quota exceeded PerMinute")
                    return SimpleNamespace(text='{"ok": true}')

            return SimpleNamespace(models=_Models())

        with patch.dict(os.environ, {"GEMINI_API_KEYS": "key1,key2", "GEMINI_API_KEY": "key1"}, clear=False):
            # 1. key1 returns 429 -> rotates immediately to key2 on same model
            txt, err = generate_with_key_rotation(
                "key1",
                ["gemini-3.1-flash-lite"],
                fake_client_factory,
                contents="test",
                config=None,
            )
            assert err is None
            assert txt == '{"ok": true}'
            assert calls == [("key1", "gemini-3.1-flash-lite"), ("key2", "gemini-3.1-flash-lite")]

            # 2. Subsequent call skips exhausted key1 immediately (no wasted 429 call!)
            calls.clear()
            txt2, _ = generate_with_key_rotation(
                "key1",
                ["gemini-3.1-flash-lite"],
                fake_client_factory,
                contents="test2",
                config=None,
            )
            assert txt2 == '{"ok": true}'
            assert calls == [("key2", "gemini-3.1-flash-lite")]

            # 3. Exhausting key2 as well triggers clean GeminiRateLimitError
            def always_429(api_key):
                class _Models:
                    def generate_content(self, model, contents, config):
                        raise Exception("429 RESOURCE_EXHAUSTED")

                return SimpleNamespace(models=_Models())

            try:
                generate_with_key_rotation(
                    "key1",
                    ["gemini-3.1-flash-lite"],
                    always_429,
                    contents="test3",
                    config=None,
                    raise_on_rate_limit=True,
                )
                assert False, "Expected GeminiRateLimitError"
            except GeminiRateLimitError as rl:
                assert "15 طلب/دقيقة" in str(rl)

        # 4. Live priority guard defers uncached background usage batch immediately
        with live_request_guard():
            assert is_live_priority_active() is True
            # Use a fake uncached word id to force missing_items deferral path
            from app.db import get_db
            import uuid
            add_res = client.post("/api/vocab/add-from-clipboard", json={
                "text": f"prio_{uuid.uuid4().hex[:5]}",
                "arabic": "اختبار",
                "is_special": False,
            })
            wid = add_res.json()["word"]["id"]
            try:
                with get_db() as conn:
                    conn.execute("UPDATE vocabulary_words SET usage_meta_json = '' WHERE id = ?", (wid,))
                res = client.post("/api/vocab/usage-meta/batch", json={"word_ids": [wid]})
                assert res.status_code == 200
                assert res.json().get("deferred") is True
            finally:
                with get_db() as conn:
                    conn.execute("DELETE FROM vocabulary_words WHERE id = ?", (wid,))
    finally:
        clear_cooldowns()


def test_grammar_guards_headword_pct_and_when_short_ar_v40(client):
    """Verifies duplicate-word & V2 swap rejection, headword_usage_pct, and Synonym Schema v2 when_short_ar."""
    from app.services.usage_analyzer import (
        _looks_like_conjugated_sentence,
        is_clean_same_sentence_swap,
        is_usage_meta_valid_v6,
        normalize_usage_meta,
    )
    from app.services.synonym_analyzer import (
        is_synonym_meta_valid,
        normalize_synonym_meta_list,
    )

    # 1. Duplicate finite verb in simple clause MUST be rejected
    assert _looks_like_conjugated_sentence("Im heutigen Spiel ist alles ist drin für uns.") is False
    assert _looks_like_conjugated_sentence("Im heutigen Spiel ist alles drin für uns.") is True

    # 2. Broken V2 word-order swap MUST be rejected
    assert is_clean_same_sentence_swap(
        "Im heutigen Spiel ist alles drin für uns.",
        "Im heutigen Spiel jede Chance besteht für uns.",
        headword="alles ist drin",
        alt_word="jede Chance besteht",
    ) is False
    assert is_clean_same_sentence_swap(
        "Im heutigen Spiel ist alles drin für uns.",
        "Im heutigen Spiel ist alles möglich für uns.",
        headword="alles ist drin",
        alt_word="alles möglich",
    ) is True

    # 3. headword_usage_pct normalized cleanly in [5, 98]
    norm_u = normalize_usage_meta({
        "frequency": "daily",
        "context": "street",
        "headword_usage_pct": 91,
        "spoken_note": "تعبير يومي شائع جداً للفرص المفتوحة.",
        "headword_pos": "phrase",
        "quick_example": "Im heutigen Spiel ist alles drin für uns.",
        "quick_example_ar": "في مباراة اليوم كل شيء وارد لنا.",
        "street_mode": "both_fine",
        "street_alternative": "alles möglich",
        "street_alt_pos": "phrase",
        "street_alt_meaning_ar": "كل شيء ممكن",
        "street_alt_grammar": "تعبير صفي مباشر",
        "street_usage_pct": 65,
        "work_vs_street": {
            "work_use_ar": "يُستخدم في النقاشات غير الرسمية أثناء العمل والرياضة.",
            "street_use_ar": "تعبير يومي منتشر جداً بين الأصدقاء والمباريات.",
        },
        "street_example": "Im heutigen Spiel ist alles möglich für uns.",
        "street_example_ar": "في مباراة اليوم كل شيء ممكن لنا.",
    }, word="alles ist drin", arabic="كل شيء ممكن / وارد")
    assert norm_u is not None
    assert norm_u["headword_usage_pct"] == 91
    assert is_usage_meta_valid_v6(norm_u, word="alles ist drin")

    # 4. Synonym when_short_ar + V2 rejection + normalized key matching
    syns = normalize_synonym_meta_list(
        [
            {
                "word": "alles möglich",
                "meaning_ar": "كل شيء ممكن",
                "when_short_ar": "تعبير محايد يصلح لكل السياقات",
                "pos": "phrase",
                "same_pos": True,
                "match_pct": 90,
                "register": "both",
                "fits_main_sentence": True,
                "swapped_example": "Im heutigen Spiel ist alles möglich für uns.",
                "swapped_example_ar": "في مباراة اليوم كل شيء ممكن لنا.",
                "diff_ar": "مرادف مباشر أوضح في السياقات العامة.",
            },
            {
                "word": "jede Chance besteht",
                "meaning_ar": "كل الفرص قائمة",
                "when_short_ar": "تقييم رسمي للفرص قبل القرار",
                "pos": "phrase",
                "same_pos": True,
                "match_pct": 75,
                "register": "work",
                "fits_main_sentence": True,
                "swapped_example": "Im heutigen Spiel jede Chance besteht für uns.",
                "swapped_example_ar": "في مباراة اليوم كل فرصة قائمة لنا.",
                "diff_ar": "صياغة رسمية بترتيب فعل مختلف ولا تركب بنفس موضع الجملة.",
            },
        ],
        ["alles möglich", "jede Chance besteht"],
        headword="alles ist drin",
        headword_pos="phrase",
        quick_example="Im heutigen Spiel ist alles drin für uns.",
    )
    assert syns is not None
    assert syns[0]["when_short_ar"] == "تعبير محايد يصلح لكل السياقات"
    assert syns[0]["fits_main_sentence"] is True
    assert syns[1]["when_short_ar"] == "تقييم رسمي للفرص قبل القرار"
    assert syns[1]["fits_main_sentence"] is False
    assert syns[1]["swapped_example"] is None
    assert is_synonym_meta_valid(
        syns,
        ["alles möglich", "jede Chance besteht"],
        headword="alles ist drin",
        headword_pos="phrase",
        quick_example="Im heutigen Spiel ist alles drin für uns.",
    )


def test_quick_translate_tts_cache_and_ui_v40(client):
    """Verifies /api/translate/quick SQLite cache, /api/tts disk & immutable cache headers, and v40 UI markers."""
    import uuid
    from unittest.mock import AsyncMock, MagicMock, patch
    from app.db import get_db
    from app.services.fast_media import TTS_CACHE_DIR, get_tts_cache_key

    term = f"Zufallstest_{uuid.uuid4().hex[:6]}"
    digest = get_tts_cache_key(term, lang="de", voice="default", rate="1.0")
    tts_file = TTS_CACHE_DIR / f"{digest}.mp3"

    try:
        # 1. /api/translate/quick Layer 2 (Google gtx primary) -> SQLite Layer 1 cache hit (no second HTTP call)
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = [[["تجربة عشوائية", term]]]
        mock_client = MagicMock()
        mock_client.get = AsyncMock(return_value=mock_resp)

        with patch("app.services.fast_media._get_http_client", return_value=mock_client):
            r1 = client.post("/api/translate/quick", json={"text": term})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["arabic_meaning"] == "تجربة عشوائية"
        assert d1["source"] == "google_translate"
        assert d1["cached"] is False
        assert mock_client.get.await_count == 1

        # Second call MUST hit SQLite cache directly (upstream HTTP never called!)
        mock_fail_client = MagicMock()
        mock_fail_client.get = AsyncMock(side_effect=AssertionError("Should hit SQLite cache"))
        with patch("app.services.fast_media._get_http_client", return_value=mock_fail_client):
            r2 = client.post("/api/translate/quick", json={"text": term})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["cached"] is True
        assert d2["arabic_meaning"] == "تجربة عشوائية"

        # 2. /api/tts disk caching & immutable browser headers
        fake_mp3 = b"ID3\x03\x00\x00\x00\x00\x00\x00" + (b"\xff\xfb\x90\x00" * 40)
        mock_tts_resp = MagicMock()
        mock_tts_resp.status_code = 200
        mock_tts_resp.content = fake_mp3
        mock_tts_client = MagicMock()
        mock_tts_client.get = AsyncMock(return_value=mock_tts_resp)

        with patch("app.services.fast_media._get_http_client", return_value=mock_tts_client):
            t1 = client.get("/api/tts", params={"text": term, "lang": "de"})
        assert t1.status_code == 200
        assert t1.headers.get("content-type", "").startswith("audio/mpeg")
        assert "immutable" in t1.headers.get("cache-control", "")
        assert t1.headers.get("x-tts-cache") == "MISS"
        assert t1.content == fake_mp3

        t2 = client.get("/api/tts", params={"text": term, "lang": "de"})
        assert t2.status_code == 200
        assert t2.headers.get("x-tts-cache") == "HIT"
        assert t2.content == fake_mp3

        # 3. Verify v40 UI markers in static/index.html
        html_res = client.get("/")
        assert html_res.status_code == 200
        html = html_res.text
        assert "Vocab Tutor (v49)" in html
        assert 'dir="ltr" title="Akkusativ (+A)"' in html
        assert "alt-syn-when" in html
        assert "headword_usage_pct" in html
        assert "/api/translate/quick" in html
        assert "/api/tts?text=" in html
    finally:
        with get_db() as conn:
            conn.execute("DELETE FROM translation_cache WHERE text_lower = ?", (term.lower(),))
        if tts_file.exists():
            tts_file.unlink()


def test_separable_verb_validator_and_own_example_v41(client):
    """
    Verifies deterministic separable-verb validator rejects unsplit infinitives in position 2,
    accepts properly split/conjugated separable verbs, validates Schema v3 own_example,
    and checks v41 UI dual-part bracket highlighting + 📝 مثالها button markers.
    """
    from pathlib import Path
    from app.services.usage_analyzer import (
        _looks_like_conjugated_sentence,
        has_unsplit_separable_verb_error,
    )
    from app.services.synonym_analyzer import (
        SYNONYM_SCHEMA_VERSION,
        is_synonym_meta_valid,
        normalize_synonym_meta_list,
    )

    assert SYNONYM_SCHEMA_VERSION == 3

    # 1. Deterministic Python validator MUST reject unsplit separable infinitives at position 2
    assert has_unsplit_separable_verb_error("Die dunklen Wände aufnehmen viel Licht.") is True
    assert _looks_like_conjugated_sentence("Die dunklen Wände aufnehmen viel Licht.") is False
    assert has_unsplit_separable_verb_error("Die Preise auf dem Markt absacken heute stark.") is True
    assert _looks_like_conjugated_sentence("Die Preise auf dem Markt absacken heute stark.") is False
    assert has_unsplit_separable_verb_error("Wir weggehen heute Abend zusammen aus.") is True
    assert has_unsplit_separable_verb_error("Ich habe aus Versehen den Kaffee auf den Tisch auskippen.") is True
    assert has_unsplit_separable_verb_error("Viele Experten anzweifeln den Erfolg dieses Plans.") is True

    # 2. Properly conjugated & split separable verbs + valid modals/subordinates/participles MUST pass
    for valid_sent in [
        "Die dunklen Wände nehmen viel Licht auf.",
        "Die Preise auf dem Markt sacken heute stark ab.",
        "Der Schwamm saugt das Wasser schnell auf.",
        "Man kann viel Licht aufnehmen.",
        "Du solltest dir nichts vormachen.",
        "Ich hoffe, dass die Preise nicht absinken.",
        "Er wirkt nach dem Spiel völlig abgeschlagen.",
        "Die dunklen Wände absorbieren viel Licht.",
        "Die Preise sind stark abgesunken.",
        "Wir sind durch den Stau in Zeitnot hineingeraten.",
    ]:
        assert has_unsplit_separable_verb_error(valid_sent) is False, f"False positive on: {valid_sent}"
        assert _looks_like_conjugated_sentence(valid_sent) is True, f"Rejected valid sentence: {valid_sent}"

    # 3. Schema v3 #15 absorbieren: broken unsplit swap rejected; fits_main_sentence=False requires own_example
    expected = ["aufnehmen", "aufsaugen", "dämpfen"]
    syns_v3 = normalize_synonym_meta_list(
        [
            {
                "word": "aufnehmen",
                "meaning_ar": "يمتص / يستوعب",
                "when_short_ar": "امتصاص الضوء أو استيعاب المعلومات",
                "pos": "verb",
                "same_pos": True,
                "match_pct": 80,
                "register": "both",
                "fits_main_sentence": True,
                "swapped_example": "Die dunklen Wände nehmen viel Licht auf.",
                "swapped_example_ar": "الجدران الداكنة تمتص الكثير من الضوء.",
                "diff_ar": "أكثر عمومية من الفعل العلمي absorbieren.",
            },
            {
                "word": "aufsaugen",
                "meaning_ar": "يتشرب",
                "when_short_ar": "امتصاص السوائل بواسطة مادة مسامية",
                "pos": "verb",
                "same_pos": True,
                "match_pct": 65,
                "register": "both",
                "fits_main_sentence": False,
                "swapped_example": None,
                "swapped_example_ar": None,
                "own_example": "Der Schwamm saugt das Wasser schnell auf.",
                "own_example_ar": "الإسفنجة تمتص الماء بسرعة.",
                "diff_ar": "يُستخدم للسوائل وليس للضوء.",
            },
            {
                "word": "dämpfen",
                "meaning_ar": "يخفف / يمتص",
                "when_short_ar": "تقليل حدة الصوت أو الإضاءة",
                "pos": "verb",
                "same_pos": True,
                "match_pct": 70,
                "register": "both",
                "fits_main_sentence": False,
                "swapped_example": None,
                "swapped_example_ar": None,
                "own_example": "Dicke Vorhänge dämpfen den Lärm von der Straße.",
                "own_example_ar": "الستائر السميكة تخفف ضجيج الشارع.",
                "diff_ar": "يقلل الأثر ولا يعني الامتصاص الفيزيائي الكامل.",
            },
        ],
        expected,
        headword="absorbieren",
        headword_pos="verb",
        quick_example="Die dunklen Wände absorbieren viel Licht.",
    )
    assert syns_v3 is not None
    assert syns_v3[0]["schema_version"] == 3
    assert syns_v3[0]["fits_main_sentence"] is True
    assert syns_v3[1]["fits_main_sentence"] is False
    assert syns_v3[1]["own_example"] == "Der Schwamm saugt das Wasser schnell auf."
    assert is_synonym_meta_valid(
        syns_v3, expected, headword="absorbieren", headword_pos="verb", quick_example="Die dunklen Wände absorbieren viel Licht."
    )

    # AI claiming fits_main_sentence=True with unsplit "Die dunklen Wände aufsaugen viel Licht." MUST be downgraded cleanly!
    broken_downgrade = normalize_synonym_meta_list(
        [
            {
                "word": "aufnehmen",
                "meaning_ar": "يمتص",
                "when_short_ar": "امتصاص مادة أو ضوء",
                "pos": "verb",
                "same_pos": True,
                "match_pct": 80,
                "register": "both",
                "fits_main_sentence": True,
                "swapped_example": "Die dunklen Wände nehmen viel Licht auf.",
                "swapped_example_ar": "الجدران الداكنة تمتص الكثير من الضوء.",
                "diff_ar": "مرادف شائع.",
            },
            {
                "word": "aufsaugen",
                "meaning_ar": "يتشرب",
                "when_short_ar": "امتصاص السوائل بإسفنجة",
                "pos": "verb",
                "same_pos": True,
                "match_pct": 65,
                "register": "both",
                "fits_main_sentence": True,
                "swapped_example": "Die dunklen Wände aufsaugen viel Licht.",
                "swapped_example_ar": "الجدران تتشرب الضوء.",
                "own_example": "Der Schwamm saugt das Wasser schnell auf.",
                "own_example_ar": "الإسفنجة تمتص الماء بسرعة.",
                "diff_ar": "للسوائل فقط.",
            },
        ],
        ["aufnehmen", "aufsaugen"],
        headword="absorbieren",
        headword_pos="verb",
        quick_example="Die dunklen Wände absorbieren viel Licht.",
    )
    assert broken_downgrade is not None
    assert broken_downgrade[1]["fits_main_sentence"] is False
    assert broken_downgrade[1]["swapped_example"] is None
    assert broken_downgrade[1]["own_example"] == "Der Schwamm saugt das Wasser schnell auf."

    # 4. Verify v43 UI tokens for 🔁 تركب هنا / ⚠️ لسياق تاني / ✨ حلّل الكارت / headword arrow / infinite scroll / trailing comma cleanup
    index_path = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"
    content = index_path.read_text(encoding="utf-8")
    for tok in (
        "Vocab Tutor (v49)",
        ">v49</span>",
        "doc-enrich-progress-strip",
        "pollDocumentEnrichmentStatus",
        "isBareGrammarCaseToken",
        ".syn-own-btn",
        ".syn-bare-row",
        "✨ حلّل الكارت",
        "buildVocabCardHTML",
        "cleanDisplayHeadword",
        "normalizeSynKeyClient",
        "🔁 تركب هنا",
        "⚠️ لسياق تاني",
        "⚠️ مثال لسياق مختلف:",
        "extractStarterTargetParts",
        "_SEPARABLE_PREFIX_LIST",
    ):
        assert tok in content, f"Missing v43 token: {tok}"

    # Verify normalized key matching accepts trailing commas/punctuation and Schema v2 + v3 safely
    v2_compat = [{
        "schema_version": 2,
        "word": "Steigerung,",
        "meaning_ar": "زيادة",
        "pos": "noun",
        "same_pos": True,
        "match_pct": 90,
        "register": "work",
        "register_label_ar": "عمل",
        "fits_main_sentence": True,
        "swapped_example": "Die Gewerkschaft fordert eine spürbare Steigerung der Löhne.",
        "swapped_example_ar": "النقابة تطالب بزيادة ملموسة في الأجور.",
        "diff_ar": "مرادف رسمي شائع.",
    }]
    assert is_synonym_meta_valid(
        v2_compat,
        ["Steigerung"],
        headword="die Anhebung",
        headword_pos="noun",
        quick_example="Die Gewerkschaft fordert eine spürbare Anhebung der Löhne.",
    )


def test_mymemory_chunking_and_direct_translate_v45(client):
    """Verifies Google gtx primary, MyMemory fallback with 500-byte chunking, bloated single-word TM rejection, and cache."""
    import time
    from unittest.mock import patch
    from app.services.fast_media import split_text_utf8_chunks, _decode_and_validate_mymemory, _is_suspicious_short_translation
    from app.db import get_db

    long_ar = (
        "نحن ندرس اللغة الألمانية كل يوم لكي نتحسن في العمل والحياة اليومية "
        "ونستطيع التحدث بثقة أمام الناس والمجتمع دون أي تردد أو خوف! "
        "كما نحفظ المفردات الشائعة والمتلازمات اللفظية المهمة باستمرار، "
        "وعندما نسمع تعبيرات جديدة في المحادثات اليومية نسجلها فوراً مع معانيها الدقيقة بالعربية."
    )
    assert len(long_ar.encode("utf-8")) > 500
    chunks = split_text_utf8_chunks(long_ar, max_bytes=420)
    assert len(chunks) >= 2
    assert all(len(c.encode("utf-8")) <= 420 for c in chunks)

    assert _decode_and_validate_mymemory({
        "responseStatus": 200,
        "responseData": {"translatedText": "MYMEMORY WARNING: QUERY LENGTH LIMIT EXCEEDED"},
    }) == ""

    assert _is_suspicious_short_translation("Vorwarnung", "فقط نصيحه اذا لم يكن هناك زواج") is True
    assert _is_suspicious_short_translation("Vorwarnung", "تحذير مسبق") is False

    ts = int(time.time() * 1000)
    sample_ar = f"أريد التدرب الآن {ts}"
    sample_de = f"Vorwarnung_{ts}"

    class _FakeResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
        def json(self):
            return self._payload

    class _FakeGtxPrimaryClient:
        def __init__(self):
            self.urls = []
        async def get(self, url, params=None, timeout=4.0):
            self.urls.append(url)
            if "translate.googleapis.com" in url:
                return _FakeResp(200, [[["إنذار مسبق", sample_de]]])
            raise AssertionError(f"Should not hit fallback when gtx succeeded: {url}")

    class _FakeMyMemoryFallbackClient:
        async def get(self, url, params=None, timeout=4.0):
            if "api.mymemory.translated.net" in url:
                if params and params.get("q") == sample_de:
                    # Simulate bloated TM garbage for single German word
                    return _FakeResp(200, {"responseStatus": 200, "responseData": {"translatedText": "فقط نصيحه اذا لم يكن هناك زواج"}})
                return _FakeResp(200, {"responseStatus": 200, "responseData": {"translatedText": f"Ich will jetzt üben {ts}"}})
            return _FakeResp(503, {})

    try:
        # 1. Verify Google gtx runs FIRST (Layer 2) for single words
        gtx_client = _FakeGtxPrimaryClient()
        with patch("app.services.fast_media._get_http_client", return_value=gtx_client):
            rg = client.post("/api/translate/quick", json={"text": sample_de, "source": "de", "target": "ar"})
            assert rg.status_code == 200
            assert rg.json()["source"] == "google_translate"
            assert rg.json()["arabic_meaning"] == "إنذار مسبق"
            assert any("translate.googleapis.com" in u for u in gtx_client.urls)

        # Clean sample_de and verify bloated MyMemory garbage is REJECTED & never cached!
        with get_db() as conn:
            conn.execute("DELETE FROM translation_cache WHERE text_lower = ?", (sample_de.lower(),))

        with patch("app.services.fast_media._get_http_client", return_value=_FakeMyMemoryFallbackClient()):
            r_rej = client.post("/api/translate/quick", json={"text": sample_de, "source": "de", "target": "ar"})
            assert r_rej.status_code == 200
            assert r_rej.json()["arabic_meaning"] == ""
            assert r_rej.json()["source"] == "unavailable"

            # Normal multi-word MyMemory fallback still succeeds & caches
            r1 = client.post("/api/translate/direct", json={"text": sample_ar, "source": "ar", "target": "de"})
            assert r1.status_code == 200
            assert r1.json()["cached"] is False
            assert r1.json()["source"] == "mymemory"
            assert "Ich will jetzt" in r1.json()["translated_text"]

        r2 = client.post("/api/translate/direct", json={"text": sample_ar, "source": "ar", "target": "de"})
        assert r2.status_code == 200
        assert r2.json()["cached"] is True
        assert r2.json()["source"] == "sqlite_cache"
    finally:
        with get_db() as conn:
            conn.execute("DELETE FROM translation_cache WHERE text_lower IN (?, ?)", (sample_de.lower(), f"ar>de:{sample_ar.lower()}"))


def test_upload_auto_enrichment_case_strip_and_oftmals_merge_v47(client):
    """Verifies POST /api/upload triggers background full enrichment, strips case tags from synonyms, and ranks oftmals oft at 95%."""
    import json
    from unittest.mock import patch
    from app.services.doc_enricher import run_full_document_enrichment_sync, get_document_enrichment_status

    doc = docx.Document()
    tbl = doc.add_table(rows=1, cols=3)
    tbl.rows[0].cells[0].text = "Deutsch"
    tbl.rows[0].cells[1].text = "Arabisch"
    tbl.rows[0].cells[2].text = "Synonym"
    row = tbl.add_row().cells
    row[0].text = "beachten"
    row[1].text = "يراعي"
    row[2].text = "+A"
    bio = io.BytesIO()
    doc.save(bio)
    bio.seek(0)

    mock_enrich_items = [{
        "page": 1,
        "word": "beachten",
        "spoken_word": "beachten",
        "youglish_query": "beachten",
        "arabic": "يراعي",
        "synonym": "+A, beruecksichtigen",
        "synonym_list": ["+A", "beruecksichtigen"],
        "is_verb": True,
        "perfekt": "hat beachtet",
        "praeteritum": "beachtete",
        "examples": [{"tag": "مثال", "de": "Man muss die Regeln beachten.", "ar": "يجب مراعاة القواعد."}],
    }]

    called_docs = []
    with patch("app.routers.upload.enrich_vocabulary_batch", return_value=mock_enrich_items):
        with patch("app.routers.upload.schedule_document_enrichment", side_effect=lambda did: (called_docs.append(did) or True)):
            up = client.post(
                "/api/upload",
                data={"title": "Upload Auto Enrich Test"},
                files={"file": ("auto_enrich.docx", bio.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
            )
    assert up.status_code == 200
    body = up.json()
    assert body["enrichment_started"] is True
    did = body["document_id"]
    assert did in called_docs

    try:
        # Bare +A must be stripped from synonymList & converted to akk
        w_res = client.get(f"/api/documents/{did}/words")
        assert w_res.status_code == 200
        w_item = w_res.json()["words"][0]
        assert "+A" not in w_item["synonymList"]
        assert "beruecksichtigen" in w_item["synonymList"]
        assert w_item["grammatical_case"] == "akk"
        wid = w_item["id"]

        # Verify mocked full 3-stage enrichment + /enrichment-status endpoint
        with patch("app.services.doc_enricher.enrich_usage_batch_ai", return_value={
            wid: {
                "usage_schema_version": 7, "frequency": "daily", "context": "work",
                "headword_usage_pct": 85, "spoken_note": "مهمة في العمل",
                "quick_example": "Man muss die Regeln beachten.", "quick_example_ar": "يجب مراعاة القواعد.",
                "headword_pos": "verb", "street_mode": "original_is_natural",
            }
        }), patch("app.services.doc_enricher.enrich_preposition_batch_ai", return_value={
            wid: {
                "schema_version": 3, "pos": "verb", "is_reflexive": False, "usage_mode": "direct_only",
                "direct_pattern": "etwas (+A) beachten", "direct_note_ar": "فعل متعدٍ مباشر",
                "direct_example": "Beachten Sie das Schild.", "direct_example_ar": "انتبه إلى اللوحة.",
                "has_preposition": False, "items": [], "pattern_tip_ar": None,
            }
        }), patch("app.services.doc_enricher.enrich_synonym_batch_ai", return_value={
            wid: [{
                "schema_version": 3, "word": "beruecksichtigen", "meaning_ar": "يأخذ بالاعتبار",
                "when_short_ar": "مراعاة ظروف معينة", "pos": "verb", "same_pos": True,
                "match_pct": 90, "register": "work", "register_label_ar": "عمل",
                "fits_main_sentence": True,
                "swapped_example": "Man muss die Regeln beruecksichtigen.",
                "swapped_example_ar": "يجب مراعاة القواعد.",
                "own_example": None, "own_example_ar": None, "diff_ar": "مرادف رسمي دقيق",
            }]
        }):
            run_full_document_enrichment_sync(did, batch_size=10, delay_seconds=0)

        st_res = client.get(f"/api/documents/{did}/enrichment-status")
        assert st_res.status_code == 200
        st_data = st_res.json()
        assert st_data["total"] == 1
        assert st_data["usage_done"] == 1
        assert st_data["prep_done"] == 1
        assert st_data["synonym_done"] == 1
        assert st_data["pct"] == 100
        assert st_data["state"] == "done"
    finally:
        client.delete(f"/api/documents/{did}")

    # Verify UI merge fix for oftmals (oft 95% ranked above vielfach 85%) via Node VM
    import subprocess
    from pathlib import Path
    html_path = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"
    js_check = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const html = fs.readFileSync(process.argv[1], 'utf8');
const i1 = html.indexOf('      function normalizeSynKeyClient(raw)');
const i2 = html.indexOf('      function renderSynonymTableHTML(item)', i1);
const ctx = {
  activeSwappedSynByWord: new Map(),
  escapeHTML: s => String(s || ''),
  formatMixedArabicHTML: s => String(s || ''),
  stripLeadingWarningPrefix: s => String(s || ''),
  cleanSpokenStreetAlt: s => String(s || ''),
};
vm.runInNewContext(html.slice(i1, i2) + '\nthis.renderUnifiedSubstitutesHTML = renderUnifiedSubstitutesHTML;\nthis.isBareGrammarCaseToken = isBareGrammarCaseToken;', ctx);
const outHtml = ctx.renderUnifiedSubstitutesHTML({
  id: 470, word: 'oftmals',
  synonymList: ['häufig', 'oft', 'vielfach', 'meistens'],
  usage_meta: {
    street_mode: 'both_fine', street_alternative: 'oft', street_usage_pct: 60,
    street_example: 'Das passiert oft ohne eine klare Vorwarnung.', street_example_ar: 'ar',
  },
  synonym_meta: [
    { schema_version: 3, word: 'häufig', meaning_ar: 'غالباً', when_short_ar: 'تكرار', pos: 'adjective', same_pos: true, match_pct: 95, register: 'both', fits_main_sentence: true, swapped_example: 'Das passiert häufig ohne eine klare Vorwarnung.', swapped_example_ar: 'ar' },
    { schema_version: 3, word: 'oft', meaning_ar: 'مرّات عديدة', when_short_ar: 'في أوقات متفرقة', pos: 'adjective', same_pos: true, match_pct: 95, register: 'both', fits_main_sentence: true, swapped_example: 'Das passiert oft ohne eine klare Vorwarnung.', swapped_example_ar: 'ar', diff_ar: 'أكثر اختصاراً' },
    { schema_version: 3, word: 'vielfach', meaning_ar: 'في حالات عديدة', when_short_ar: 'أمثلة كثيرة', pos: 'adjective', same_pos: true, match_pct: 85, register: 'work', fits_main_sentence: true, swapped_example: 'Das passiert vielfach ohne eine klare Vorwarnung.', swapped_example_ar: 'ar', diff_ar: 'رسمي' },
  ],
});
assert(outHtml.indexOf('data-syn-swap-word="oft"') < outHtml.indexOf('data-syn-swap-word="vielfach"'));
assert(outHtml.includes('95%') && !outHtml.includes('60%'));
assert(outHtml.includes('🗣️ شارع'));
assert.strictEqual(ctx.renderUnifiedSubstitutesHTML({ id: 99, synonymList: ['+D+A', '+A'], usage_meta: null, synonym_meta: [] }), '');
"""
    res_node = subprocess.run(["node", "-e", js_check, str(html_path)], capture_output=True, text=True, check=False)
    assert res_node.returncode == 0, res_node.stderr


def test_normalize_preposition_meta_dativ_genitiv_rescue():
    from app.services.preposition_analyzer import normalize_preposition_meta, is_preposition_meta_valid_v3

    raw_unterliegen = {
        "pos": "verb",
        "is_reflexive": False,
        "usage_mode": "required_prep",
        "items": [
            {
                "preposition": "unterliegen",
                "case": "Dativ",
                "case_short": "+D",
                "strength": "required",
                "formula": "unterliegen (+D)",
                "when_ar": "تستخدم عندما يخضع شيء ما لقانون أو رقابة",
                "mini_example": "Alle Waren unterliegen der strengen Kontrolle.",
                "mini_example_ar": "تخضع جميع البضائع للرقابة الصارمة.",
            }
        ],
    }
    normed = normalize_preposition_meta(raw_unterliegen, "unterliegen +", "يخضع لـ")
    assert normed is not None and is_preposition_meta_valid_v3(normed)
    assert normed["usage_mode"] == "direct_only"
    assert normed["direct_pattern"] == "unterliegen (+D)"


def test_tts_arabic_zero_gemini_and_caching(client, monkeypatch):
    from app.services import fast_media

    assert fast_media.clean_arabic_tts_text("يعتمد على (شيء) / يعوّل على / يثق") == "يعتمد على، يعوّل على"

    calls = []

    class _FakeResp:
        status_code = 200
        content = b"ID3" + (b"\x11" * 256)

    class _FakeClient:
        async def get(self, url, params=None, timeout=None):
            calls.append((url, params))
            return _FakeResp()

    monkeypatch.setattr(fast_media, "_get_http_client", lambda: _FakeClient())

    unique_ar = "اختبار نطق عربي فريد تلقائي"
    digest = fast_media.get_tts_cache_key(
        fast_media.clean_arabic_tts_text(unique_ar), lang="ar", voice="default", rate="1.0"
    )
    cache_file = fast_media.TTS_CACHE_DIR / f"{digest}.mp3"
    if cache_file.exists():
        cache_file.unlink()

    try:
        r1 = client.get("/api/tts", params={"text": unique_ar, "lang": "ar"})
        assert r1.status_code == 200
        assert r1.headers.get("content-type", "").startswith("audio/mpeg")
        assert r1.headers.get("X-TTS-Lang") == "ar"
        assert r1.headers.get("X-TTS-Cache") == "MISS"
        assert len(calls) == 1
        assert calls[0][1]["tl"] == "ar"

        r2 = client.get("/api/tts", params={"text": unique_ar, "lang": "ar"})
        assert r2.status_code == 200
        assert r2.headers.get("X-TTS-Cache") == "HIT"
        assert len(calls) == 1
    finally:
        if cache_file.exists():
            cache_file.unlink()


def test_group_review_dialogue_cache_and_groq_first(client, monkeypatch):
    from app.services import review_generator

    # Test dirty clipboard cleaning & target headword presence check
    assert review_generator._clean_clipboard_phrase("mittels 🔊 —") == "mittels"
    assert not review_generator._sentence_contains_target_headword(
        "Nach dem Meeting war ich völlig ratlos.", "die Interaktion"
    )
    assert review_generator._sentence_contains_target_headword(
        "Die gute Interaktion im Team hilft uns sehr.", "die Interaktion"
    )

    words_res = client.get("/api/documents/1/words", params={"sort": "alpha"}).json()["words"]

    # Mock LLM for single-card retry test:
    # In isolated temp DB, words_res[1] == 'abarbeiten' so valid sentences include 'abarbeiten' or 'arbeite ... ab'.
    assert len(words_res) >= 20
    starred_early = words_res[1]["id"]
    learned_early = words_res[2]["id"]
    slice_ids = [w["id"] for w in words_res[10:20]]

    with get_db() as conn:
        conn.execute("UPDATE vocabulary_words SET is_special = 1 WHERE id = ?", (starred_early,))
        conn.execute(
            "INSERT INTO user_progress (word_id, is_learned, is_review) VALUES (?, 0, 0) "
            "ON CONFLICT(word_id) DO UPDATE SET is_learned = 0",
            (starred_early,),
        )
        conn.execute(
            "INSERT INTO user_progress (word_id, is_learned, is_review) VALUES (?, 1, 0) "
            "ON CONFLICT(word_id) DO UPDATE SET is_learned = 1",
            (learned_early,),
        )
        conn.execute("DELETE FROM group_review_dialogues WHERE doc_id = 1 AND group_index = 1")

    groq_calls = []
    gemini_calls = []

    def fake_groq(prompt, system_prompt):
        groq_calls.append(prompt)
        return {
            "title_ar": "حوار تجربة في المكتب",
            "lines": [
                {"speaker": "Sara", "de": "Wir müssen heute effizient arbeiten.", "ar": "علينا العمل بكفاءة اليوم."},
                {"speaker": "Omar", "de": "Ja, das stimmt völlig.", "ar": "نعم، هذا صحيح تماماً."},
            ],
            "used_words": [
                {"word_id": slice_ids[0], "headword": words_res[10]["word"], "forms_in_text": ["effizient"], "kind": "current"},
                {"word_id": starred_early, "headword": words_res[1]["word"], "forms_in_text": ["heute"], "kind": "recycled"},
            ],
        }

    def fake_gemini(prompt, system_prompt):
        gemini_calls.append(prompt)
        return {
            "title_ar": "حوار بديل",
            "lines": [{"speaker": "A", "de": "Hallo Welt.", "ar": "مرحبا."}],
            "used_words": [],
        }

    monkeypatch.setattr(review_generator, "_call_groq_json", fake_groq)
    monkeypatch.setattr(review_generator, "_call_gemini_json", fake_gemini)

    try:
        r_list_empty = client.get("/api/documents/1/group-reviews")
        assert r_list_empty.status_code == 200
        assert r_list_empty.json()["items"] == []

        r1 = client.post("/api/documents/1/group-reviews/1", json={"word_ids": slice_ids, "sort": "alpha"})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["provider"] == "groq"
        assert d1["cached"] is False
        assert starred_early in d1["recycled_word_ids"]
        assert learned_early not in d1["recycled_word_ids"]
        assert len(groq_calls) == 1
        assert len(gemini_calls) == 0

        # Second call hits SQLite cache (0 LLM calls)
        r2 = client.post("/api/documents/1/group-reviews/1", json={"word_ids": slice_ids, "sort": "alpha"})
        assert r2.status_code == 200
        assert r2.json()["cached"] is True
        assert len(groq_calls) == 1

        # GET cached list returns 1 item with 0 LLM calls
        r_list = client.get("/api/documents/1/group-reviews")
        assert r_list.status_code == 200
        assert len(r_list.json()["items"]) == 1

        # Force refresh falls back to Gemini only when Groq returns None
        monkeypatch.setattr(review_generator, "_call_groq_json", lambda p, s: None)
        r3 = client.post(
            "/api/documents/1/group-reviews/1?force_refresh=true",
            json={"word_ids": slice_ids, "sort": "alpha"},
        )
        assert r3.status_code == 200
        assert r3.json()["provider"] == "gemini"
        assert len(gemini_calls) == 1
    finally:
        with get_db() as conn:
            conn.execute("DELETE FROM group_review_dialogues WHERE doc_id = 1 AND group_index = 1")
            conn.execute("UPDATE vocabulary_words SET is_special = 0 WHERE id = ?", (starred_early,))
            conn.execute("DELETE FROM user_progress WHERE word_id IN (?, ?)", (starred_early, learned_early))


def test_word_review_sentence_cache_and_candidate_priority(client, monkeypatch, tmp_path):
    from app.services import review_generator

    monkeypatch.setenv("COACH_DB_PATH", str(tmp_path / "missing_coach.db"))

    # Test dirty clipboard cleaning & target headword presence check
    assert review_generator._clean_clipboard_phrase("mittels 🔊 —") == "mittels"
    assert not review_generator._sentence_contains_target_headword(
        "Nach dem Meeting war ich völlig ratlos.", "die Interaktion"
    )
    assert review_generator._sentence_contains_target_headword(
        "Die gute Interaktion im Team hilft uns sehr.", "die Interaktion"
    )

    words_res = client.get("/api/documents/1/words", params={"sort": "alpha"}).json()["words"]

    # Mock LLM for single-card retry test:
    # In isolated temp DB, words_res[1] == 'abarbeiten' so valid sentences include 'abarbeiten' or 'arbeite ... ab'.
    target_id = words_res[0]["id"]
    starred_cand = words_res[3]["id"]
    learned_cand = words_res[4]["id"]

    with get_db() as conn:
        conn.execute("UPDATE vocabulary_words SET is_special = 1 WHERE id = ?", (starred_cand,))
        conn.execute(
            "INSERT INTO user_progress (word_id, is_learned, is_review) VALUES (?, 0, 0) "
            "ON CONFLICT(word_id) DO UPDATE SET is_learned = 0",
            (starred_cand,),
        )
        conn.execute(
            "INSERT INTO user_progress (word_id, is_learned, is_review) VALUES (?, 1, 0) "
            "ON CONFLICT(word_id) DO UPDATE SET is_learned = 1",
            (learned_cand,),
        )
        conn.execute("DELETE FROM word_review_sentences WHERE word_id = ?", (target_id,))

    groq_calls = []

    def fake_groq(prompt, system_prompt):
        groq_calls.append(prompt)
        return {
            "sentence_de": "Wir müssen diese Liste morgen ruhig im Büro abarbeiten.",
            "sentence_ar": "سنناقش الموضوع غداً بهدوء في المكتب.",
            "used_candidates": [
                {"word_id": starred_cand, "headword": words_res[3]["word"], "form_in_sentence": "ruhig"},
                {"word_id": learned_cand, "headword": words_res[4]["word"], "form_in_sentence": "Büro"},
            ],
        }

    monkeypatch.setattr(review_generator, "_call_groq_json", fake_groq)
    monkeypatch.setattr(review_generator, "_call_gemini_json", lambda p, s: None)

    try:
        r1 = client.post(f"/api/words/{target_id}/review-sentence")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["provider"] == "groq"
        assert d1["cached"] is False
        recycled_ids = [rw["word_id"] for rw in d1["recycled_words"]]
        assert starred_cand in recycled_ids
        assert learned_cand not in recycled_ids
        assert len(groq_calls) == 1

        # Second call returns cached with 0 LLM calls
        r2 = client.post(f"/api/words/{target_id}/review-sentence")
        assert r2.status_code == 200
        assert r2.json()["cached"] is True
        assert len(groq_calls) == 1

        # Document-level cached list endpoint returns it
        r_doc = client.get("/api/documents/1/review-sentences")
        assert r_doc.status_code == 200
        assert str(target_id) in r_doc.json()["items"]
    finally:
        with get_db() as conn:
            conn.execute("DELETE FROM word_review_sentences WHERE word_id = ?", (target_id,))
            conn.execute("UPDATE vocabulary_words SET is_special = 0 WHERE id = ?", (starred_cand,))
            conn.execute("DELETE FROM user_progress WHERE word_id IN (?, ?)", (starred_cand, learned_cand))


def test_auto_review_and_review_ui_markers(client):
    html = client.get("/").text
    for token in (
        'id="auto-review-toggle-btn"',
        'id="auto-review-dock"',
        'id="ar-hide-dock-btn"',
        'id="ar-toggle-cardbar-btn"',
        'data-ar-hide-cardbar="1"',
        "hideBothAutoReviewBars",
        "buildStartFromHereButtonHTML",
        'class="start-from-here-btn no-print"',
        "▶ ابدأ من هنا",
        'data-autoreview-from="${wordId}"',
        "Number(it.id) === targetId",
        '<option value="30">صمت 30s</option>',
        "clampAutoReviewPauseSec",
        "portal-zoom",
        "vocab_autoplay_prefs_v1",
        "buildGroupReviewStripHTML",
        "playTtsSegmentPromise",
        'id="rotation-review-toggle-btn"',
        'id="rotation-review-count-pill"',
        'id="clipboard-mode-bar"',
        'id="clip-deck-filter-all"',
        'id="clip-deck-filter-special"',
        'id="clip-deck-sort-btn"',
        'id="clip-deck-back-btn"',
        "openClipboardCardsMode",
        "showClipboardCardsView",
        "returnFromClipboardMode",
        "buildClipboardCardHTML",
        "data-clip-toggle-special",
        "data-clip-delete",
        "data-clip-enrich",
        "cache: 'no-store'",
        'id="word-jump-popover"',
        'id="word-jump-input"',
        'id="word-jump-buckets"',
        'id="study-word-count-pill"',
        "vocab_last_pos_v1",
        "vocab_last_doc_id_v1",
        "isRestoringPosition",
        "jumpToCardIndex",
        "renderWordJumpBuckets",
        "vocab-card-jump-pulse",
        "saveLastViewedPosition",
        "resolveSavedCardIndex",
    ):
        assert token in html
    assert '<option value="1">صمت 1s</option>' in html
    assert '<option value="30">صمت 30s</option>' in html
    # Ensure broken piggyback companion strip & popover are removed from document cards
    assert "data-companion-review-slot" not in html
    assert "renderCompanionReviewBoxHTML" not in html
    # Ensure duplicate ▶️ button next to images was removed in favor of ▶ ابدأ من هنا pill
    assert 'class="meta-util-btn" title="ابدأ المراجعة التلقائية من هنا">▶️</button>' not in html


def test_round_robin_pool_and_batch_review_sentences(client, monkeypatch, tmp_path):
    import sqlite3
    from app.services import review_generator

    # Test dirty clipboard cleaning & target headword presence check
    assert review_generator._clean_clipboard_phrase("mittels 🔊 —") == "mittels"
    assert not review_generator._sentence_contains_target_headword(
        "Nach dem Meeting war ich völlig ratlos.", "die Interaktion"
    )
    assert review_generator._sentence_contains_target_headword(
        "Die gute Interaktion im Team hilft uns sehr.", "die Interaktion"
    )

    words_res = client.get("/api/documents/1/words", params={"sort": "alpha"}).json()["words"]

    # Mock LLM for single-card retry test:
    # In isolated temp DB, words_res[1] == 'abarbeiten' so valid sentences include 'abarbeiten' or 'arbeite ... ab'.
    assert len(words_res) >= 6
    target_ids = [w["id"] for w in words_res[:3]]
    starred_a = words_res[3]["id"]
    starred_b = words_res[4]["id"]
    long_clip_dup = words_res[3]["word"]

    coach_db = tmp_path / "test_german_coach_readonly.db"
    c_conn = sqlite3.connect(str(coach_db))
    c_conn.execute("CREATE TABLE clips (id INTEGER PRIMARY KEY, text TEXT, arabic_meaning TEXT, label TEXT)")
    c_conn.executemany(
        "INSERT INTO clips (id, text, arabic_meaning, label) VALUES (?, ?, ?, ?)",
        [
            (1, "ratlos", "حائر", "wort"),
            (2, "Dieser sehr lange Satz hat viel mehr als fünf Wörter drin", "طويل", "satz"),
            (3, "sich bemühen", "يجتهد", "verb"),
            (4, long_clip_dup, "مكرر من المميز", "dup"),
        ],
    )
    c_conn.commit()
    c_conn.close()
    monkeypatch.setenv("COACH_DB_PATH", str(coach_db))

    with get_db() as conn:
        conn.execute(
            "UPDATE vocabulary_words SET is_special = 1 WHERE id IN (?, ?)",
            (starred_a, starred_b),
        )
        conn.execute(
            "DELETE FROM word_review_sentences WHERE word_id IN ({})".format(
                ",".join("?" for _ in target_ids)
            ),
            tuple(target_ids),
        )

    batch_calls = []

    def fake_batch_gemini(prompt, system_prompt):
        batch_calls.append(prompt)
        return {
            "items": [
                {
                    "word_id": target_ids[0],
                    "sentence_de": "Man wirkt ratlos, wenn man alles allein abarbeiten muss.",
                    "sentence_ar": "يبدو المرء حائراً عندما يضطر لإنجاز كل شيء وحده.",
                    "used_cand_id": 1,
                    "recycled_form_in_sentence": "ratlos",
                    "naturalness": 9,
                },
                {
                    "word_id": target_ids[1],
                    "sentence_de": "Wir müssen uns bemühen, diese Aufgaben pünktlich abzuarbeiten.",
                    "sentence_ar": "يجب أن نجتهد لإنجاز هذه المهام في موعدها.",
                    "used_cand_id": 1,
                    "recycled_form_in_sentence": "bemühen",
                    "naturalness": 9,
                },
                {
                    "word_id": target_ids[2],
                    "sentence_de": f"Er bleibt ruhig, obwohl man das Feuer abbrennen und {words_res[3]['word']} sieht.",
                    "sentence_ar": "يبقى هادئاً رغم ذلك.",
                    "used_cand_id": 1,
                    "recycled_form_in_sentence": words_res[3]["word"],
                    "naturalness": 9,
                },
            ]
        }

    monkeypatch.setattr(review_generator, "_call_gemini_json", fake_batch_gemini)
    monkeypatch.setattr(review_generator, "_call_groq_json", lambda p, s: None)

    try:
        stats_res = client.get("/api/documents/1/review-sentences/stats?sort=alpha")
        assert stats_res.status_code == 200
        stats = stats_res.json()
        assert stats["total_words"] == len(words_res)
        # Clipboard comes FIRST and deduplicates long_clip_dup (words_res[3]) so starred_pool_count == 1 (words_res[4])
        assert stats["clipboard_pool_count"] == 3  # "ratlos", "sich bemühen", long_clip_dup
        assert stats["starred_pool_count"] >= 1

        # Verify Clipboard-First ordering: first 2 items pull from clipboard, then starred
        r_batch = client.post(
            "/api/documents/1/review-sentences/batch",
            json={"word_ids": target_ids, "force_refresh": False, "sort": "alpha"},
        )
        assert r_batch.status_code == 200
        b1 = r_batch.json()
        assert b1["provider"] == "gemini"
        assert b1["generated_count"] == 3
        assert len(batch_calls) == 1
        assert b1["items"][str(target_ids[0])]["recycled_words"][0]["source"] == "clipboard"
        assert b1["items"][str(target_ids[0])]["recycled_words"][0]["headword"] == "ratlos"
        assert b1["items"][str(target_ids[1])]["recycled_words"][0]["source"] == "clipboard"
        assert b1["items"][str(target_ids[1])]["recycled_words"][0]["headword"] == "sich bemühen"
        assert b1["items"][str(target_ids[2])]["recycled_words"][0]["source"] == "clipboard"

        # Second call returns all 3 from SQLite cache with 0 extra LLM calls
        r_batch2 = client.post(
            "/api/documents/1/review-sentences/batch",
            json={"word_ids": target_ids, "force_refresh": False, "sort": "alpha"},
        )
        assert r_batch2.status_code == 200
        b2 = r_batch2.json()
        assert b2["cached_count"] == 3
        assert b2["generated_count"] == 0
        assert len(batch_calls) == 1

        # Rate-limit error from Gemini returns clean 429 Arabic status message instead of hanging
        from app.services.gemini_keys import GeminiRateLimitError

        def raise_rl(_p, _s):
            raise GeminiRateLimitError(review_generator.GEMINI_RATE_LIMIT_SHORT_AR)

        monkeypatch.setattr(review_generator, "_call_gemini_json", raise_rl)
        r_rl = client.post(
            "/api/documents/1/review-sentences/batch",
            json={"word_ids": [target_ids[0]], "force_refresh": True, "sort": "alpha"},
        )
        assert r_rl.status_code == 429
        assert "تم الوصول للحد المؤقت لـ Gemini" in r_rl.json()["detail"]
    finally:
        with get_db() as conn:
            conn.execute(
                "DELETE FROM word_review_sentences WHERE word_id IN ({})".format(
                    ",".join("?" for _ in target_ids)
                ),
                tuple(target_ids),
            )
            conn.execute(
                "UPDATE vocabulary_words SET is_special = 0 WHERE id IN (?, ?)",
                (starred_a, starred_b),
            )


def test_cooldown_window_copy_paste_guardrail_and_batch_cap(client, monkeypatch, tmp_path):
    import json
    from app.services import review_generator

    monkeypatch.setenv("COACH_DB_PATH", str(tmp_path / "missing_coach.db"))

    # 1. Verify batch cap == 5 and zero 8b models
    assert review_generator.MAX_REVIEW_BATCH_SIZE == 5
    assert all("8b" not in m.lower() for m in review_generator.GROQ_CANDIDATE_MODELS)

    # 2. Verify copy-paste overlap detector
    assert review_generator.has_high_example_overlap(
        "Wir können durch den Park abkürzen, da wir ohnehin schon spät dran sind.",
        "Wir können durch den Park abkürzen.",
    )
    assert not review_generator.has_high_example_overlap(
        "Auf dem Heimweg vom Büro müssen wir heute über die Hauptstraße fahren.",
        "Wir können durch den Park abkürzen.",
    )

    # Test dirty clipboard cleaning & target headword presence check
    assert review_generator._clean_clipboard_phrase("mittels 🔊 —") == "mittels"
    assert not review_generator._sentence_contains_target_headword(
        "Nach dem Meeting war ich völlig ratlos.", "die Interaktion"
    )
    assert review_generator._sentence_contains_target_headword(
        "Die gute Interaktion im Team hilft uns sehr.", "die Interaktion"
    )

    words_res = client.get("/api/documents/1/words", params={"sort": "alpha"}).json()["words"]

    # Mock LLM for single-card retry test:
    # In isolated temp DB, words_res[1] == 'abarbeiten' so valid sentences include 'abarbeiten' or 'arbeite ... ab'.
    assert len(words_res) >= 12
    target_w = words_res[1]
    prev_w = words_res[0]
    cands_w = [words_res[6], words_res[7], words_res[8]]

    with get_db() as conn:
        conn.execute(
            "UPDATE vocabulary_words SET is_special = 1 WHERE id IN (?, ?, ?)",
            (cands_w[0]["id"], cands_w[1]["id"], cands_w[2]["id"]),
        )
        conn.execute(
            "UPDATE vocabulary_words SET usage_meta_json = ? WHERE id = ?",
            (json.dumps({"quick_example": "Wir können durch den Park abkürzen."}), target_w["id"]),
        )
        # Seed previous neighbor card #0 using cands_w[0] so cooldown pushes cands_w[0] behind cands_w[1]
        conn.execute(
            """
            INSERT INTO word_review_sentences (
                word_id, doc_id, sentence_de, sentence_ar, recycled_words_json, provider
            ) VALUES (?, 1, 'Vorheriger Nachbarsatz.', 'جملة سابقة.', ?, 'groq')
            ON CONFLICT(word_id) DO UPDATE SET
                recycled_words_json = excluded.recycled_words_json
            """,
            (prev_w["id"], json.dumps([{"word_id": cands_w[0]["id"], "headword": cands_w[0]["word"]}])),
        )
        conn.execute("DELETE FROM word_review_sentences WHERE word_id = ?", (target_w["id"],))

    single_calls = []

    def fake_single_with_copy_paste_then_fresh(prompt, system_prompt):
        single_calls.append(prompt)
        if len(single_calls) == 1:
            # First attempt lazily copies quick_example -> must be REJECTED by guardrail
            return {
                "sentence_de": "Wir können durch den Park abkürzen, da wir spät sind.",
                "sentence_ar": "نسخة مكررة.",
                "used_cand_id": 1,
                "form_in_sentence": cands_w[1]["word"],
                "naturalness": 9,
            }
        # Retry returns fresh scenario including target 'abarbeiten' AND tries to stuff 2 candidates -> must cap at 1
        return {
            "sentence_de": f"Nach dem Meeting wollte er die Liste trotz {cands_w[1]['word']} ruhig abarbeiten.",
            "sentence_ar": "بعد الاجتماع أراد إنجاز القائمة بهدوء.",
            "used_candidates": [
                {"word_id": cands_w[1]["id"], "headword": cands_w[1]["word"], "form_in_sentence": cands_w[1]["word"]},
                {"word_id": cands_w[2]["id"], "headword": cands_w[2]["word"], "form_in_sentence": "genau"},
            ],
        }

    monkeypatch.setattr(review_generator, "_call_gemini_json", fake_single_with_copy_paste_then_fresh)
    monkeypatch.setattr(review_generator, "_call_groq_json", lambda p, s: None)

    try:
        r = client.post(f"/api/words/{target_w['id']}/review-sentence?sort=alpha")
        assert r.status_code == 200
        data = r.json()
        # Cooldown check: candidate #1 in prompt MUST be cands_w[1] (not neighbor prev_w's cands_w[0])
        assert cands_w[1]["word"] in single_calls[0]
        # Copy-paste retry triggered cleanly
        assert len(single_calls) == 2
        assert "Nach dem Meeting" in data["sentence_de"]
        # Max 1 recycled word enforced
        assert len(data["recycled_words"]) == 1
        assert data["recycled_words"][0]["word_id"] == cands_w[1]["id"]

        # Verify batch API rejects copy-pasted items & caps at 5 cards max
        batch_ids = [w["id"] for w in words_res[2:9]]  # 7 IDs passed -> capped at 5
        batch_calls = []

        def fake_batch_cap(prompt, system_prompt):
            batch_calls.append(prompt)
            items = []
            for idx, wid in enumerate(batch_ids[:5]):
                cand_word = cands_w[idx % 3]["word"]
                w_row = next(x for x in words_res if x["id"] == wid)
                clean_target = w_row["word"].replace("der ", "").replace("die ", "").replace("das ", "").replace("/", "")
                items.append(
                    {
                        "word_id": wid,
                        "sentence_de": f"Im Café konnte er {clean_target} mit {cand_word} gut verbinden.",
                        "sentence_ar": "تحدث الزميل بصراحة اليوم.",
                        "used_cand_id": 1,
                        "form_in_sentence": cand_word,
                        "naturalness": 9,
                    }
                )
            return {"items": items}

        monkeypatch.setattr(review_generator, "_call_gemini_json", fake_batch_cap)
        r_b = client.post(
            "/api/documents/1/review-sentences/batch",
            json={"word_ids": batch_ids, "force_refresh": True, "sort": "alpha"},
        )
        assert r_b.status_code == 200
        b_data = r_b.json()
        assert b_data["provider"] == "gemini"
        assert len(b_data["items"]) <= 5
        for wid_str in b_data["items"]:
            assert len(b_data["items"][wid_str]["recycled_words"]) <= 1
    finally:
        with get_db() as conn:
            conn.execute(
                "DELETE FROM word_review_sentences WHERE word_id IN ({})".format(
                    ",".join("?" for _ in ([prev_w["id"], target_w["id"]] + [w["id"] for w in words_res[2:9]]))
                ),
                tuple([prev_w["id"], target_w["id"]] + [w["id"] for w in words_res[2:9]]),
            )
            conn.execute(
                "UPDATE vocabulary_words SET is_special = 0 WHERE id IN (?, ?, ?)",
                (cands_w[0]["id"], cands_w[1]["id"], cands_w[2]["id"]),
            )
            conn.execute("UPDATE vocabulary_words SET usage_meta_json = '' WHERE id = ?", (target_w["id"],))


def test_contextual_quick_translate_cache_and_fallback(client, monkeypatch):
    from unittest.mock import AsyncMock
    from app.db import context_translation_cache_key
    from app.services import fast_media as fm

    ctx_sent = "Das war nur ein bloßer Zufall im Büro."
    ck, _, _ = context_translation_cache_key("bloßer", ctx_sent)
    with get_db() as conn:
        conn.execute("DELETE FROM context_word_translations WHERE cache_key = ?", (ck,))

    groq_mock = AsyncMock(
        return_value={
            "context_meaning_ar": "مجرد",
            "other_meanings_ar": "عارٍ • مكشوف",
            "lemma": "bloß",
        }
    )
    monkeypatch.setattr(fm, "_call_groq_context_meaning", groq_mock)

    try:
        r1 = client.post(
            "/api/translate/quick",
            json={"text": "bloßer", "context_sentence": ctx_sent},
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["context_meaning_ar"] == "مجرد"
        assert d1["other_meanings_ar"] == "عارٍ • مكشوف"
        assert d1["lemma"] == "bloß"
        assert d1["is_contextual"] is True
        assert d1["provider"] == "groq"
        assert d1["cached"] is False
        assert groq_mock.await_count == 1

        # Second call with same (word + sentence) uses SQLite cache (0 Groq calls)
        r2 = client.post(
            "/api/translate/quick",
            json={"text": "bloßer", "context_sentence": ctx_sent},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["cached"] is True
        assert d2["context_meaning_ar"] == "مجرد"
        assert groq_mock.await_count == 1

        # Fallback when Groq returns None: returns free fallback cleanly with is_contextual=False
        other_sent = "Er fasste das heiße Metall mit bloßer Hand an."
        ck2, _, _ = context_translation_cache_key("bloßer", other_sent)
        with get_db() as conn:
            conn.execute("DELETE FROM context_word_translations WHERE cache_key = ?", (ck2,))

        class _FakeResp:
            status_code = 200
            def json(self):
                return [[["عارٍ", "bloßer", None, None]]]

        fake_client = AsyncMock()
        fake_client.get = AsyncMock(return_value=_FakeResp())
        monkeypatch.setattr(fm, "_call_groq_context_meaning", AsyncMock(return_value=None))
        monkeypatch.setattr(fm, "get_cached_translation", lambda *a, **kw: "")
        monkeypatch.setattr(fm, "_get_http_client", lambda: fake_client)

        rf = client.post(
            "/api/translate/quick",
            json={"text": "bloßer", "context_sentence": other_sent},
        )
        assert rf.status_code == 200
        df = rf.json()
        assert df["is_contextual"] is False
        assert df["provider"] == "fallback"
        assert df["context_meaning_ar"] == "عارٍ"

        html = client.get("/").text
        for tok in ("sel-ctx-badge", "sel-other-meanings", "context_sentence", "في السياق", "جاري الترجمة بالسياق"):
            assert tok in html
    finally:
        with get_db() as conn:
            conn.execute("DELETE FROM context_word_translations WHERE word = 'bloßer'")


def test_rotation_pool_and_missing_clip_sentences(client, tmp_path, monkeypatch):
    """Verifies 0ms rotation-pool endpoint (read-only clips + starred) and <=5 missing-clip generation with Gemini + Groq fallback."""
    import json
    import sqlite3
    from app.services import review_generator

    coach_db = tmp_path / "isolated_coach.db"
    c_conn = sqlite3.connect(coach_db)
    c_conn.execute(
        """
        CREATE TABLE clips (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            arabic_meaning TEXT DEFAULT '',
            examples_json TEXT DEFAULT '[]',
            usage_meta_json TEXT DEFAULT ''
        )
        """
    )
    # 1. Clip with existing quick_example in usage_meta_json (should require 0 AI calls!)
    c_conn.execute(
        "INSERT INTO clips (text, arabic_meaning, examples_json, usage_meta_json) VALUES (?, ?, ?, ?)",
        (
            "ohnehin",
            "على أي حال",
            "[]",
            json.dumps({
                "quick_example": "Wir müssen das Formular ohnehin noch ausfüllen.",
                "quick_example_ar": "يجب أن نملأ الاستمارة على أي حال.",
            }, ensure_ascii=False),
        ),
    )
    # 2. Clip with trailing UI icon & empty examples (needs_sentence=True)
    c_conn.execute(
        "INSERT INTO clips (text, arabic_meaning, examples_json, usage_meta_json) VALUES (?, ?, ?, ?)",
        ("mittels\n🔊\n—", "بواسطة", "[]", "{}"),
    )
    # 3. Second missing clip to test batch <= 5 & caching
    c_conn.execute(
        "INSERT INTO clips (text, arabic_meaning, examples_json, usage_meta_json) VALUES (?, ?, ?, ?)",
        ("bezüglich\n🔊", "بخصوص", "[]", "{}"),
    )
    # 4. Clip that also gets starred in doc 1 (should deduplicate cleanly!)
    c_conn.execute(
        "INSERT INTO clips (text, arabic_meaning, examples_json, usage_meta_json) VALUES (?, ?, ?, ?)",
        ("abarbeiten", "ينجز بالتتابع", json.dumps([{"de": "Ich muss heute viele Mails abarbeiten.", "ar": "يجب أن أنجز رسائل كثيرة اليوم."}]), "{}"),
    )
    c_conn.commit()
    c_conn.close()

    monkeypatch.setenv("COACH_DB_PATH", str(coach_db))

    with get_db() as conn:
        words = conn.execute(
            "SELECT id, word FROM vocabulary_words WHERE document_id = 1 ORDER BY id ASC LIMIT 2"
        ).fetchall()
        assert len(words) == 2
        w_star_1 = words[0]
        w_star_2 = words[1]
        conn.execute("UPDATE vocabulary_words SET is_special = 1 WHERE id IN (?, ?)", (w_star_1["id"], w_star_2["id"]))
        conn.execute(
            "UPDATE vocabulary_words SET usage_meta_json = ? WHERE id = ?",
            (json.dumps({"quick_example": "Der erste Punkt ist schon erledigt.", "quick_example_ar": "النقطة الأولى منجزة بالفعل."}), w_star_1["id"]),
        )
        conn.execute("DELETE FROM clipboard_item_sentences WHERE clip_key IN ('mittels', 'bezüglich')")

    try:
        # 1. Pool loads in 0ms without calling any LLM
        pool_all = client.get("/api/documents/1/rotation-pool?source=all&sort=alpha")
        assert pool_all.status_code == 200
        pdata = pool_all.json()
        keys = [it["key"] for it in pdata["items"]]
        assert "ohnehin" in keys
        assert "mittels" in keys
        assert "bezüglich" in keys
        # Cleaned UI icons
        mittels_item = next(it for it in pdata["items"] if it["key"] == "mittels")
        assert mittels_item["word_de"] == "mittels"
        assert mittels_item["needs_sentence"] is True
        ohnehin_item = next(it for it in pdata["items"] if it["key"] == "ohnehin")
        assert ohnehin_item["needs_sentence"] is False
        assert "ohnehin" in ohnehin_item["sentence_de"]
        assert pdata["counts"]["missing_clip_sentences"] == 2
        assert pdata["counts"]["total_starred"] >= 2

        # Source filter checks
        pool_clip_only = client.get("/api/documents/1/rotation-pool?source=clipboard").json()
        assert all(it["source"] == "clipboard" for it in pool_clip_only["items"])
        pool_star_only = client.get("/api/documents/1/rotation-pool?source=starred").json()
        assert all(it["source"] == "starred" for it in pool_star_only["items"])

        # 2. Generate missing clip sentences via mocked Gemini (first call)
        gemini_calls = []
        def fake_gemini(prompt, system_prompt):
            gemini_calls.append(prompt)
            return {
                "items": [
                    {
                        "clip_key": "mittels",
                        "sentence_de": "Wir senden den Bericht mittels E-Mail ans Team.",
                        "sentence_ar": "نرسل التقرير بواسطة البريد الإلكتروني إلى الفريق.",
                    },
                    {
                        "clip_key": "bezüglich",
                        "sentence_de": "Ich habe eine Frage bezüglich des neuen Vertrags.",
                        "sentence_ar": "لدي سؤال بخصوص العقد الجديد.",
                    },
                ]
            }

        monkeypatch.setattr(review_generator, "_call_gemini_json", fake_gemini)
        gen_res = client.post("/api/rotation-pool/generate-missing-clips", json={"doc_id": 1})
        assert gen_res.status_code == 200
        gdata = gen_res.json()
        assert gdata["provider"] == "gemini"
        assert gdata["generated_count"] == 2
        assert gdata["remaining_missing"] == 0
        assert len(gemini_calls) == 1

        # Pool now has 0 missing sentences in 0ms
        pool_after = client.get("/api/documents/1/rotation-pool?source=all").json()
        assert pool_after["counts"]["missing_clip_sentences"] == 0
        mittels_after = next(it for it in pool_after["items"] if it["key"] == "mittels")
        assert "E-Mail" in mittels_after["sentence_de"]

        # Subsequent call without clip_key does 0 LLM calls
        gen_noop = client.post("/api/rotation-pool/generate-missing-clips", json={"doc_id": 1})
        assert gen_noop.status_code == 200
        assert gen_noop.json()["generated_count"] == 0
        assert gen_noop.json()["provider"] == "cache"
        assert len(gemini_calls) == 1

        # 3. Single clip regeneration falls back cleanly to Groq if Gemini hits rate limit
        def fail_gemini_rate(*args, **kwargs):
            raise review_generator.GeminiRateLimitError("rate limited")

        monkeypatch.setattr(review_generator, "_call_gemini_json", fail_gemini_rate)
        monkeypatch.setattr(
            review_generator,
            "_call_groq_json",
            lambda p, sp: {
                "items": [{
                    "clip_key": "mittels",
                    "sentence_de": "Die Daten werden mittels sicherer Verbindung übertragen.",
                    "sentence_ar": "يتم نقل البيانات بواسطة اتصال آمن.",
                }]
            },
        )
        regen_res = client.post(
            "/api/rotation-pool/generate-missing-clips",
            json={"doc_id": 1, "clip_key": "mittels", "force": True},
        )
        assert regen_res.status_code == 200
        rdata = regen_res.json()
        assert rdata["provider"] == "groq"
        assert rdata["generated_count"] == 1
        assert "Verbindung" in rdata["items"][0]["sentence_de"]
    finally:
        with get_db() as conn:
            conn.execute("UPDATE vocabulary_words SET is_special = 0 WHERE id IN (?, ?)", (w_star_1["id"], w_star_2["id"]))
            conn.execute("UPDATE vocabulary_words SET usage_meta_json = '' WHERE id = ?", (w_star_1["id"],))
            conn.execute("DELETE FROM clipboard_item_sentences WHERE clip_key IN ('mittels', 'bezüglich')")


def test_sentence_memorizer_splitter_and_api(client, monkeypatch):
    """Tests all 5 deterministic splitter modes, SQLite persistence, cached mode switching (0 LLM calls), and deletion."""
    from app.services import sentence_memorizer as sm

    sample = (
        "Wenn Eltern ihre Kinder zu etwas zwingen oder bedrohen, ist das völlig falsch – "
        "und direkt gegen den Koran. Dort steht klar: Es gibt keinen Zwang im Glauben."
    )

    nat = sm.split_german_sentence(sample, "natural")
    assert nat == [
        "Wenn Eltern ihre Kinder zu etwas zwingen",
        "oder bedrohen,",
        "ist das völlig falsch –",
        "und direkt gegen den Koran.",
        "Dort steht klar:",
        "Es gibt keinen Zwang im Glauben.",
    ]

    punc = sm.split_german_sentence(sample, "punctuation")
    assert punc == [
        "Wenn Eltern ihre Kinder zu etwas zwingen oder bedrohen,",
        "ist das völlig falsch –",
        "und direkt gegen den Koran.",
        "Dort steht klar:",
        "Es gibt keinen Zwang im Glauben.",
    ]

    conj = sm.split_german_sentence(sample, "conjunctions")
    assert conj == [
        "Wenn Eltern ihre Kinder zu etwas zwingen",
        "oder bedrohen, ist das völlig falsch –",
        "und direkt gegen den Koran.",
        "Dort steht klar:",
        "Es gibt keinen Zwang im Glauben.",
    ]

    w3 = sm.split_german_sentence(sample, "words_3")
    assert len(w3) == 9
    assert w3[0] == "Wenn Eltern ihre"
    assert all(chunk != "–" for chunk in w3)

    w4 = sm.split_german_sentence(sample, "words_4")
    assert len(w4) == 7
    assert w4[0] == "Wenn Eltern ihre Kinder"
    assert w4[-1] == "Zwang im Glauben."

    # Orphan trailing 1-word check in words_3 (4 words -> 1 single 4-word chunk, not [3, 1])
    assert sm.split_german_sentence("Eins zwei drei vier.", "words_3") == ["Eins zwei drei vier."]

    # Verify /sentences/ UI page loads cleanly with no-store headers & core controls
    page_res = client.get("/sentences/")
    assert page_res.status_code == 200
    assert "no-store" in page_res.headers.get("cache-control", "")
    for tok in ("input-sentence-de", "btn-split-save", "حفظ الجمل والمقاطع", "playChunksSequentially", "portal-zoom"):
        assert tok in page_res.text

    # Mock LLM calls (Groq-first) to verify create -> cache hit -> new split -> delete
    llm_calls = []

    def fake_groq(prompt, system_prompt):
        llm_calls.append(prompt)
        if '"full_translation_ar"' in system_prompt:
            return {
                "full_translation_ar": "إذا أجبر الآباء أطفالهم على شيء أو هددوهُم، فهذا خطأ تماماً – وضد القرآن مباشرةً. مكتوب هناك بوضوح: لا إكراه في الدين.",
                "chunk_translations": [
                    {"idx": 0, "ar": "إذا أجبر الآباء أطفالهم على شيء"},
                    {"idx": 1, "ar": "أو هددوهُم،"},
                    {"idx": 2, "ar": "فهذا خطأ تماماً –"},
                    {"idx": 3, "ar": "وضد القرآن مباشرةً."},
                    {"idx": 4, "ar": "مكتوب هناك بوضوح:"},
                    {"idx": 5, "ar": "لا إكراه في الدين."},
                ],
                "glossary": [
                    {"word_de": "zwingen", "lemma_de": "zwingen", "meaning_ar": "يجبر"},
                    {"word_de": "steht", "lemma_de": "stehen", "meaning_ar": "مكتوب / وارد في النص"},
                    {"word_de": "im Glauben", "lemma_de": "der Glaube", "meaning_ar": "في الدين"},
                ],
            }
        return {
            "chunk_translations": [
                {"idx": i, "ar": f"ترجمة المقطع {i + 1}"}
                for i in range(15)
            ]
        }

    monkeypatch.setattr(sm, "_call_groq_json", fake_groq)

    created_id = None
    try:
        r_create = client.post(
            "/api/memory-sentences",
            json={"text_de": sample, "split_mode": "natural", "tag": "دين"},
        )
        assert r_create.status_code == 200
        cdata = r_create.json()
        created_id = cdata["id"]
        assert cdata["default_split_mode"] == "natural"
        assert cdata["tag"] == "دين"
        assert cdata["provider"] == "groq"
        assert len(cdata["chunks"]) == 6
        assert cdata["chunks"][4]["de"] == "Dort steht klar:"
        assert cdata["chunks"][4]["ar"] == "مكتوب هناك بوضوح:"
        assert len(cdata["glossary"]) == 3
        assert len(llm_calls) == 1

        # GET returns newest-first in 0ms (0 LLM calls)
        r_list = client.get("/api/memory-sentences")
        assert r_list.status_code == 200
        items = r_list.json()["items"]
        assert any(it["id"] == created_id for it in items)
        assert len(llm_calls) == 1

        # Switching to already-cached mode 'natural' makes ZERO LLM calls
        r_cached = client.post(f"/api/memory-sentences/{created_id}/split", json={"split_mode": "natural"})
        assert r_cached.status_code == 200
        assert r_cached.json()["cached"] is True
        assert r_cached.json()["provider"] == "cache"
        assert len(llm_calls) == 1

        # Switching to uncached 'words_3' makes 1 LLM call, caches it, then subsequent call hits cache
        r_new = client.post(f"/api/memory-sentences/{created_id}/split", json={"split_mode": "words_3"})
        assert r_new.status_code == 200
        ndata = r_new.json()
        assert ndata["cached"] is False
        assert ndata["split_mode"] == "words_3"
        assert len(ndata["chunks"]) == 9
        assert len(llm_calls) == 2

        r_new_cached = client.post(f"/api/memory-sentences/{created_id}/split", json={"split_mode": "words_3"})
        assert r_new_cached.status_code == 200
        assert r_new_cached.json()["cached"] is True
        assert len(llm_calls) == 2

        # Delete removes sentence & splits cleanly
        r_del = client.delete(f"/api/memory-sentences/{created_id}")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True
        created_id = None

        r_after_del = client.post("/api/memory-sentences/999999/split", json={"split_mode": "natural"})
        assert r_after_del.status_code == 404
    finally:
        if created_id is not None:
            client.delete(f"/api/memory-sentences/{created_id}")


def test_manual_line_splitting_and_unlimited_resplit_edit(client, monkeypatch):
    """Tests saving exact Google-Docs manual lines, Case A re-split caching (0ms on unchanged lines), and Case B text edit."""
    from app.services import sentence_memorizer as sm

    manual_sample = (
        "Laut dem Gesundheitsministerium\n"
        "verursacht Alkohol allein in Deutschland\n"
        "jedes Jahr\n"
        "rund 57 Milliarden Euro Schaden\n"
        "Im Islam ist er verboten,\n"
        "um Gesundheit und Familien zu schützen."
    )
    assert sm.extract_manual_lines(manual_sample) == [
        "Laut dem Gesundheitsministerium",
        "verursacht Alkohol allein in Deutschland",
        "jedes Jahr",
        "rund 57 Milliarden Euro Schaden",
        "Im Islam ist er verboten,",
        "um Gesundheit und Familien zu schützen.",
    ]

    llm_prompts = []

    def fake_groq(prompt, system_prompt):
        llm_prompts.append((prompt, system_prompt))
        if '"full_translation_ar"' in system_prompt:
            if "Tee" in prompt:
                return {
                    "full_translation_ar": "بحسب وزارة الصحة يسبب الشاي فائدة.",
                    "chunk_translations": [
                        {"idx": 0, "ar": "بحسب وزارة الصحة"},
                        {"idx": 1, "ar": "يسبب الشاي فائدة."},
                    ],
                    "glossary": [
                        {"word_de": "Tee", "lemma_de": "der Tee", "meaning_ar": "الشاي"},
                    ],
                }
            return {
                "full_translation_ar": "وفقاً لوزارة الصحة يسبب الكحول في ألمانيا وحدها كل عام أضراراً بنحو 57 مليار يورو. في الإسلام هو محرم لحماية الصحة والعائلات.",
                "chunk_translations": [
                    {"idx": 0, "ar": "وفقاً لوزارة الصحة"},
                    {"idx": 1, "ar": "يسبب الكحول في ألمانيا وحدها"},
                    {"idx": 2, "ar": "كل عام"},
                    {"idx": 3, "ar": "أضراراً بنحو 57 مليار يورو"},
                    {"idx": 4, "ar": "في الإسلام هو محرم،"},
                    {"idx": 5, "ar": "لحماية الصحة والعائلات."},
                ],
                "glossary": [
                    {"word_de": "verursacht", "lemma_de": "verursachen", "meaning_ar": "يُسبّب"},
                    {"word_de": "verboten", "lemma_de": "verbieten", "meaning_ar": "محرّم / ممنوع"},
                ],
            }
        # Only new/changed lines should be requested during Case A re-split!
        return {
            "chunk_translations": [
                {"idx": 1, "ar": "يسبب الكحول في ألمانيا وحدها كل عام"},
            ]
        }

    monkeypatch.setattr(sm, "_call_groq_json", fake_groq)

    page_html = client.get("/sentences/").text
    for tok in ("data-toggle-edit", "data-save-edit", "data-merge-up", "data-composer-preset", "/edit"):
        assert tok in page_html

    sid = None
    try:
        # 1. Save exact 6 manual lines
        r1 = client.post(
            "/api/memory-sentences",
            json={"text_de": manual_sample, "split_mode": "manual", "tag": "صحة"},
        )
        assert r1.status_code == 200
        d1 = r1.json()
        sid = d1["id"]
        assert d1["default_split_mode"] == "manual"
        assert len(d1["chunks"]) == 6
        assert d1["chunks"][2]["de"] == "jedes Jahr"
        assert d1["chunks"][2]["ar"] == "كل عام"
        assert len(llm_prompts) == 1

        # 2. Case A: Re-split ONLY (merge lines 2+3 -> 5 lines; lines 0, 3, 4, 5 UNCHANGED!)
        resplit_text = (
            "Laut dem Gesundheitsministerium\n"
            "verursacht Alkohol allein in Deutschland jedes Jahr\n"
            "rund 57 Milliarden Euro Schaden\n"
            "Im Islam ist er verboten,\n"
            "um Gesundheit und Familien zu schützen."
        )
        r_resplit = client.put(
            f"/api/memory-sentences/{sid}/edit",
            json={"raw_text_de": resplit_text},
        )
        assert r_resplit.status_code == 200
        d2 = r_resplit.json()
        assert d2["resplit_only"] is True
        assert len(d2["chunks"]) == 5
        assert d2["chunks"][1]["de"] == "verursacht Alkohol allein in Deutschland jedes Jahr"
        assert d2["chunks"][1]["ar"] == "يسبب الكحول في ألمانيا وحدها كل عام"
        # Unchanged lines kept their cached Arabic translations in 0ms!
        assert d2["chunks"][0]["ar"] == "وفقاً لوزارة الصحة"
        assert d2["chunks"][4]["ar"] == "لحماية الصحة والعائلات."
        # Full translation & glossary stayed untouched & LLM was NOT asked for full_translation_ar!
        assert d2["full_translation_ar"] == d1["full_translation_ar"]
        assert d2["glossary"] == d1["glossary"]
        assert len(llm_prompts) == 2
        assert "Exakte Chunks" not in llm_prompts[1][0]
        assert "Chunks (1):" in llm_prompts[1][0]

        # 3. Repeating an already-seen line split uses memory_chunk_translations -> ZERO LLM calls!
        r_cached_edit = client.put(
            f"/api/memory-sentences/{sid}/edit",
            json={"raw_text_de": manual_sample},
        )
        assert r_cached_edit.status_code == 200
        d3 = r_cached_edit.json()
        assert d3["provider"] == "cache"
        assert len(d3["chunks"]) == 6
        assert len(llm_prompts) == 2

        # 4. Case B: Actual German word edit -> refreshes full_translation_ar & glossary
        r_word_edit = client.put(
            f"/api/memory-sentences/{sid}/edit",
            json={"raw_text_de": "Laut dem Gesundheitsministerium\nverursacht Tee Vorteil."},
        )
        assert r_word_edit.status_code == 200
        d4 = r_word_edit.json()
        assert d4["resplit_only"] is False
        assert "الشاي" in d4["full_translation_ar"]
        assert d4["glossary"][0]["word_de"] == "Tee"
        assert len(llm_prompts) == 3
    finally:
        if sid is not None:
            client.delete(f"/api/memory-sentences/{sid}")


def test_goethe_audio_silence_trimmer_end_to_end(client, tmp_path, monkeypatch):
    """Tests FFmpeg silence shortening on a synthetic 6.0s WAV (1s tone + 4s silence + 1s tone -> ~2.7s MP3), Range streaming, reprocess, mocked YouTube, and cleanup."""
    import math
    import struct
    import wave
    from pathlib import Path
    from app.services import audio_trimmer as at_mod

    trimmer_dir = tmp_path / "audio_trimmer"
    monkeypatch.setenv("AUDIO_TRIMMER_DIR", str(trimmer_dir))

    def make_wav(path: Path, sr: int = 16000) -> bytes:
        def tone(dur_s: float) -> list[int]:
            n = int(sr * dur_s)
            return [int(12000 * math.sin(2 * math.pi * 440.0 * i / sr)) for i in range(n)]

        samples = tone(1.0) + ([0] * int(sr * 4.0)) + tone(1.0)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack("<" + "h" * len(samples), *samples))
        return path.read_bytes()

    wav_path = tmp_path / "synthetic_6s.wav"
    wav_bytes = make_wav(wav_path)

    # Verify /audio-trimmer/ UI loads with no-store headers
    ui_res = client.get("/audio-trimmer/")
    assert ui_res.status_code == 200
    assert "no-store" in ui_res.headers.get("cache-control", "")
    for tok in ("btn-process-audio", "src-tab-upload", "src-tab-youtube", "صوتيات جوتة"):
        assert tok in ui_res.text

    created_ids = []
    try:
        # 1. Upload synthetic 6.0s WAV and run real FFmpeg trimmer
        up_res = client.post(
            "/api/audio-trimmer/process-upload",
            files={"file": ("goethe_sample.wav", wav_bytes, "audio/wav")},
            data={
                "title": "Goethe Synthetic 6s",
                "min_silence_sec": "2.0",
                "keep_silence_sec": "0.7",
                "noise_db": "-35",
            },
        )
        assert up_res.status_code == 200
        d = up_res.json()
        item_id = d["id"]
        created_ids.append(item_id)
        assert d["source_type"] == "upload"
        assert d["title"] == "Goethe Synthetic 6s"
        assert 5.8 <= d["original_duration_sec"] <= 6.2
        assert d["removed_pauses_count"] == 1
        assert 2.0 < d["trimmed_duration_sec"] < 3.5
        assert d["saved_duration_sec"] > 2.5

        out_mp3 = trimmer_dir / d["output_filename"]
        orig_file = trimmer_dir / d["original_filename"]
        assert out_mp3.is_file() and out_mp3.stat().st_size > 1000
        assert orig_file.is_file()

        # 2. List items returns newest-first
        list_res = client.get("/api/audio-trimmer/items")
        assert list_res.status_code == 200
        assert any(it["id"] == item_id for it in list_res.json()["items"])

        # 3. Audio streaming (200 OK, Range 206 Partial Content, download attachment)
        full_audio = client.get(f"/api/audio-trimmer/items/{item_id}/audio")
        assert full_audio.status_code == 200
        assert "audio/mpeg" in full_audio.headers.get("content-type", "")

        range_audio = client.get(f"/api/audio-trimmer/items/{item_id}/audio", headers={"Range": "bytes=0-127"})
        assert range_audio.status_code == 206
        assert len(range_audio.content) == 128

        dl_audio = client.get(f"/api/audio-trimmer/items/{item_id}/audio?download=1")
        assert dl_audio.status_code == 200
        assert "attachment" in dl_audio.headers.get("content-disposition", "").lower()

        # 4. Reprocess same original file with tighter pause (keep=0.4s)
        rep_res = client.post(
            f"/api/audio-trimmer/items/{item_id}/reprocess",
            json={"min_silence_sec": 1.2, "keep_silence_sec": 0.4, "noise_db": -35},
        )
        assert rep_res.status_code == 200
        rd = rep_res.json()
        assert rd["removed_pauses_count"] == 1
        assert 2.0 < rd["trimmed_duration_sec"] < d["trimmed_duration_sec"]

        # 5. Mocked YouTube download (ZERO network requests)
        def fake_yt_dl(url, dest_dir, file_stem):
            p = dest_dir / f"{file_stem}.wav"
            p.write_bytes(wav_bytes)
            return p, "Mocked Goethe Listening"

        monkeypatch.setattr(at_mod, "download_youtube_audio", fake_yt_dl)
        yt_res = client.post(
            "/api/audio-trimmer/process-youtube",
            json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "min_silence_sec": 2.0, "keep_silence_sec": 0.7, "noise_db": -35},
        )
        assert yt_res.status_code == 200
        yd = yt_res.json()
        created_ids.append(yd["id"])
        assert yd["source_type"] == "youtube"
        assert yd["title"] == "Mocked Goethe Listening"
        assert yd["removed_pauses_count"] == 1

        # Invalid URL rejected cleanly with 400
        bad_yt = client.post("/api/audio-trimmer/process-youtube", json={"url": "https://example.com/not-youtube"})
        assert bad_yt.status_code == 400

        # 6. Delete removes DB record AND both original/trimmed files from disk
        del_res = client.delete(f"/api/audio-trimmer/items/{item_id}")
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True
        created_ids.remove(item_id)
        assert not out_mp3.exists()
        assert not orig_file.exists()
        assert client.get(f"/api/audio-trimmer/items/{item_id}/audio").status_code == 404
    finally:
        for cid in list(created_ids):
            client.delete(f"/api/audio-trimmer/items/{cid}")


def test_b2_vocabulary_extractor_chunking_dedup_create_and_export(client, monkeypatch):
    """Tests B2 extractor chunking, DB duplicate detection, document creation/enrichment, CSV(BOM)/TXT export, and per-word TTS modal markup."""
    from app.services import b2_extractor as b2_mod

    # 1. Chunking check for > 2500 chars
    long_para = " ".join(["Die Digitalisierung verändert unsere Arbeitswelt nachhaltig."] * 60)
    chunks = b2_mod._chunk_german_text(long_para + "\n\n" + long_para, max_chars=2500, max_chunks=8)
    assert len(chunks) >= 2
    assert all(len(c) <= 2500 for c in chunks)

    # 2. Verify UI contains B2 Extractor modal & per-word Edge TTS preview button with stopPropagation
    html = client.get("/").text
    for tok in (
        'id="b2-extractor-top-btn"',
        'id="lib-b2-extract-shortcut-btn"',
        'id="b2-extractor-modal"',
        "data-b2-speak-idx",
        "cleanB2WordForTts",
        "/api/tts?text=",
        "e.stopPropagation()",
        'id="b2-save-doc-btn"',
        'id="b2-export-csv-btn"',
        'id="b2-export-txt-btn"',
    ):
        assert tok in html

    # 3. Extract with mocked Groq (finds 1 existing word + 2 new B2 words)
    with get_db() as conn:
        sample_existing = conn.execute("SELECT word FROM vocabulary_words WHERE document_id = 1 ORDER BY id ASC LIMIT 1").fetchone()
    existing_word = sample_existing["word"]

    def fake_b2_groq(prompt, system_prompt):
        if "Extrahiere aus dem gegebenen deutschen Text" in system_prompt:
            return {
                "items": [
                    {
                        "word_de": existing_word,
                        "lemma_key": existing_word,
                        "part_of_speech": "verb",
                        "cefr_level": "B2",
                        "perfekt": "",
                        "meaning_ar": "كلمة موجودة مسبقاً",
                        "source_sentence_de": f"Wir müssen {existing_word}.",
                    },
                    {
                        "word_de": 'der Zukunftsausblick, "-e',
                        "lemma_key": "Zukunftsausblick",
                        "part_of_speech": "noun",
                        "cefr_level": "B2",
                        "perfekt": "",
                        "meaning_ar": "نظرة مستقبلية",
                        "source_sentence_de": "Der Zukunftsausblick für die Wirtschaft bleibt positiv.",
                    },
                    {
                        "word_de": "entgegen/wirken + DAT",
                        "lemma_key": "entgegenwirken",
                        "part_of_speech": "verb",
                        "cefr_level": "B2",
                        "perfekt": "hat entgegengewirkt",
                        "meaning_ar": "يتصدى لـ / يواجه",
                        "source_sentence_de": "Man muss diesem Trend frühzeitig entgegenwirken.",
                    },
                ]
            }
        return {
            "items": [
                {
                    "idx": 0,
                    "frequency": "medium",
                    "context": "work",
                    "headword_usage_pct": 88,
                    "spoken_note": "كلمة رسمية واضحة",
                    "quick_example": "Unser Zukunftsausblick ist sehr vielversprechend.",
                    "quick_example_ar": "نظرتنا المستقبلية واعدة جداً.",
                    "synonyms": [
                        {
                            "synonym": "die Perspektive",
                            "meaning_ar": "المنظور / الأفق",
                            "match_pct": 85,
                            "register": "work",
                            "fits_here": True,
                            "example_de": "Unsere Perspektive ist sehr vielversprechend.",
                            "example_ar": "منظورنا واعد جداً.",
                        }
                    ],
                },
                {
                    "idx": 1,
                    "frequency": "medium",
                    "context": "work",
                    "headword_usage_pct": 82,
                    "spoken_note": "فعل مهم يأخذ داتيف",
                    "quick_example": "Wir müssen diesem Problem entgegenwirken.",
                    "quick_example_ar": "يجب أن نتصدى لهذه المشكلة.",
                    "synonyms": [],
                },
            ]
        }

    monkeypatch.setattr(b2_mod, "_call_groq_b2_json", fake_b2_groq)

    ext_res = client.post(
        "/api/b2-extractor/extract",
        json={"text_de": "Der Zukunftsausblick zeigt, dass wir dem Trend entgegenwirken müssen."},
    )
    assert ext_res.status_code == 200
    edata = ext_res.json()
    assert edata["total_extracted"] == 3
    assert edata["duplicate_count"] >= 1
    assert edata["items"][0]["already_in_db"] is True
    assert edata["items"][0]["existing_doc_title"]
    assert edata["items"][1]["already_in_db"] is False

    # 4. Export UTF-8-BOM CSV & TXT
    new_items = [it for it in edata["items"] if not it["already_in_db"]]
    csv_res = client.post("/api/b2-extractor/export", json={"title": "Test_B2", "format": "csv", "items": new_items})
    assert csv_res.status_code == 200
    assert csv_res.content.startswith(b"\xef\xbb\xbf")
    assert "Word (DE),Level,Perfekt,Meaning (AR),Context Sentence (DE)" in csv_res.content.decode("utf-8-sig")
    assert "نظرة مستقبلية" in csv_res.content.decode("utf-8-sig")

    txt_res = client.post("/api/b2-extractor/export", json={"title": "Test_B2", "format": "txt", "items": new_items})
    assert txt_res.status_code == 200
    assert "entgegen/wirken + DAT" in txt_res.text

    # 5. Create document + verify schema + cleanup
    created_doc_id = None
    try:
        cd_res = client.post(
            "/api/b2-extractor/create-document",
            json={"title": "Goethe B2 Test Extract", "items": new_items, "enrich_cards": True},
        )
        assert cd_res.status_code == 200
        cd = cd_res.json()
        created_doc_id = cd["doc_id"]
        assert cd["inserted_count"] == 2
        assert cd["enriched_count"] == 2

        words_res = client.get(f"/api/documents/{created_doc_id}/words")
        assert words_res.status_code == 200
        wlist = words_res.json()["words"]
        assert len(wlist) == 2
        by_word = {w["word"]: w for w in wlist}
        assert by_word['der Zukunftsausblick, "-e']["usage_meta"]["quick_example"] == "Unser Zukunftsausblick ist sehr vielversprechend."
        assert by_word["entgegen/wirken + DAT"]["perfekt"] == "hat entgegengewirkt"
        assert by_word["entgegen/wirken + DAT"]["grammatical_case"] == "dat"
    finally:
        if created_doc_id is not None:
            client.delete(f"/api/documents/{created_doc_id}")


def test_audio_trimmer_transcript_chunking_cache_invalidation_and_ui(client, tmp_path, monkeypatch):
    """Tests Groq Whisper word-level transcript, chunk offset merging, SQLite caching, reprocess/delete invalidation, and UI replay controls."""
    import wave
    import httpx
    from app.services import audio_trimmer as at_mod

    trimmer_dir = tmp_path / "trimmer_tr_store"
    trimmer_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AUDIO_TRIMMER_DIR", str(trimmer_dir))

    # Build synthetic German-like WAV (~1.5s speech + 2.5s silence + 1.5s speech)
    import math
    import struct

    sr = 16000
    wav_path = tmp_path / "whisper_test.wav"
    tone_a = [int(9000 * math.sin(2 * math.pi * 440.0 * i / sr)) for i in range(int(sr * 1.5))]
    silence = [0] * int(sr * 2.5)
    tone_b = [int(8000 * math.sin(2 * math.pi * 330.0 * i / sr)) for i in range(int(sr * 1.5))]
    pcm = tone_a + silence + tone_b
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * len(pcm), *pcm))

    created_ids = []
    try:
        with open(wav_path, "rb") as fh:
            up_res = client.post(
                "/api/audio-trimmer/process-upload",
                files={"file": ("goethe_hoeren.wav", fh, "audio/wav")},
                data={"title": "Goethe B2 Transcript Test", "min_silence_sec": "1.5", "keep_silence_sec": "0.6", "noise_db": "-35"},
            )
        assert up_res.status_code == 200
        item_id = up_res.json()["id"]
        created_ids.append(item_id)

        # 1. Initially uncached -> GET /transcript returns has_transcript=False (0ms)
        g0 = client.get(f"/api/audio-trimmer/items/{item_id}/transcript")
        assert g0.status_code == 200
        assert g0.json()["has_transcript"] is False
        assert g0.json()["words"] == []

        # 2. Mock Groq Whisper via real httpx.MockTransport (exercises full multipart/form-data byte serialization)
        calls = []
        monkeypatch.setattr(at_mod, "_resolve_groq_api_key", lambda: "gsk_fake_test_key")

        def mock_whisper_handler(request: httpx.Request) -> httpx.Response:
            body_bytes = request.content
            calls.append(
                {
                    "url": str(request.url),
                    "content_type": request.headers.get("content-type", ""),
                    "body": body_bytes,
                }
            )
            return httpx.Response(
                200,
                json={
                    "text": "Guten Tag. Wir beginnen jetzt.",
                    "segments": [
                        {"id": 0, "start": 0.10, "end": 1.40, "text": "Guten Tag."},
                        {"id": 1, "start": 1.50, "end": 3.40, "text": "Wir beginnen jetzt."},
                    ],
                    "words": [
                        {"word": "Guten", "start": 0.12, "end": 0.60},
                        {"word": "Tag.", "start": 0.65, "end": 1.30},
                        {"word": "Wir", "start": 1.55, "end": 1.90},
                        {"word": "beginnen", "start": 1.95, "end": 2.70},
                        {"word": "jetzt.", "start": 2.75, "end": 3.30},
                    ],
                },
            )

        monkeypatch.setattr(
            at_mod,
            "_create_whisper_http_client",
            lambda: httpx.Client(transport=httpx.MockTransport(mock_whisper_handler)),
        )

        t_res = client.post(f"/api/audio-trimmer/items/{item_id}/transcribe", json={"force": False})
        assert t_res.status_code == 200
        td = t_res.json()
        assert td["has_transcript"] is True
        assert len(calls) == 1
        assert "multipart/form-data" in calls[0]["content_type"]
        serialized_body = calls[0]["body"]
        assert isinstance(serialized_body, (bytes, bytearray))
        assert serialized_body.count(b'name="timestamp_granularities[]"') == 2
        assert b"word" in serialized_body
        assert b"segment" in serialized_body
        assert b'name="file"' in serialized_body
        assert b"audio/mpeg" in serialized_body
        assert b'name="language"' in serialized_body
        assert len(td["segments"]) == 2
        assert len(td["words"]) == 5
        assert td["words"][0]["seg_idx"] == 0
        assert td["words"][3]["word"] == "beginnen"
        assert td["words"][3]["seg_idx"] == 1
        # Clamped cleanly within trimmed_duration_sec
        assert all(w["start"] <= w["end"] for w in td["words"])

        # 3. Subsequent POST without force OR GET hits SQLite cache cleanly (ZERO additional Groq calls)
        t_res2 = client.post(f"/api/audio-trimmer/items/{item_id}/transcribe", json={"force": False})
        assert t_res2.status_code == 200
        assert len(calls) == 1

        g1 = client.get(f"/api/audio-trimmer/items/{item_id}/transcript")
        assert g1.status_code == 200
        assert g1.json()["has_transcript"] is True
        assert g1.json()["full_text"] == "Guten Tag. Wir beginnen jetzt."

        # 4. Chunk normalization offset check (>24MB multi-chunk merge)
        merged = at_mod._normalize_whisper_chunks(
            [
                (0.0, {"segments": [{"start": 0.1, "end": 1.0, "text": "Teil eins."}], "words": [{"word": "Teil", "start": 0.1, "end": 0.5}, {"word": "eins.", "start": 0.6, "end": 1.0}]}),
                (900.0, {"segments": [{"start": 0.2, "end": 1.5, "text": "Teil zwei."}], "words": [{"word": "Teil", "start": 0.2, "end": 0.7}, {"word": "zwei.", "start": 0.8, "end": 1.4}]}),
            ],
            duration_sec=1000.0,
        )
        assert merged["words"][2]["start"] == 900.2
        assert merged["words"][3]["seg_idx"] == 1

        # 4b. Test per-video B1+/B2/C1 vocabulary extraction + SQLite caching (trimmed_audio_vocab)
        from app.services import b2_extractor as b2_mod
        vocab_calls = []

        def fake_audio_b2_llm(prompt, system_prompt):
            vocab_calls.append(prompt)
            return {
                "items": [
                    {
                        "word_de": "die Unabdingbarkeit",
                        "lemma_key": "Unabdingbarkeit",
                        "part_of_speech": "noun",
                        "cefr_level": "C1",
                        "perfekt": "",
                        "meaning_ar": "الحتمية / الضرورة المطلقة",
                        "source_sentence_de": "Wir beginnen jetzt.",
                    },
                    {
                        "word_de": "ankommen auf + AKK",
                        "lemma_key": "ankommen auf",
                        "part_of_speech": "verb",
                        "cefr_level": "B2",
                        "perfekt": "ist angekommen",
                        "meaning_ar": "يتوقف على / يعتمد على",
                        "source_sentence_de": "Guten Tag.",
                    },
                    {
                        "word_de": "sorgfältig",
                        "lemma_key": "sorgfältig",
                        "part_of_speech": "adjective",
                        "cefr_level": "B1+",
                        "perfekt": "",
                        "meaning_ar": "بعناية / بدقة",
                        "source_sentence_de": "Wir beginnen jetzt.",
                    },
                ]
            }

        monkeypatch.setattr(b2_mod, "_call_groq_b2_json", fake_audio_b2_llm)

        gv0 = client.get(f"/api/audio-trimmer/items/{item_id}/vocab")
        assert gv0.status_code == 200
        assert gv0.json()["has_vocab"] is False

        ev1 = client.post(f"/api/audio-trimmer/items/{item_id}/extract-vocab", json={"force": False})
        assert ev1.status_code == 200
        ev1_data = ev1.json()
        assert ev1_data["has_vocab"] is True
        assert ev1_data["total_extracted"] == 3
        assert len(vocab_calls) == 1
        assert [x["cefr_level"] for x in ev1_data["items"]] == ["C1", "B2", "B1+"]
        assert [x["appearance_index"] for x in ev1_data["items"]] == [0, 1, 2]
        assert "in_clipboard" in ev1_data["items"][0]
        assert "is_super_starred" in ev1_data["items"][0]

        # Second POST with force=False AND GET /vocab hit SQLite cache (0 LLM calls)
        ev2 = client.post(f"/api/audio-trimmer/items/{item_id}/extract-vocab", json={"force": False})
        assert ev2.status_code == 200
        assert len(vocab_calls) == 1

        gv1 = client.get(f"/api/audio-trimmer/items/{item_id}/vocab")
        assert gv1.status_code == 200
        assert gv1.json()["has_vocab"] is True
        assert gv1.json()["total_extracted"] == 3

        # 5. Reprocessing invalidates stale transcript AND stale cached audio vocab
        rep = client.post(
            f"/api/audio-trimmer/items/{item_id}/reprocess",
            json={"min_silence_sec": 1.2, "keep_silence_sec": 0.4, "noise_db": -35},
        )
        assert rep.status_code == 200
        g_after_rep = client.get(f"/api/audio-trimmer/items/{item_id}/transcript")
        assert g_after_rep.status_code == 200
        assert g_after_rep.json()["has_transcript"] is False
        gv_after_rep = client.get(f"/api/audio-trimmer/items/{item_id}/vocab")
        assert gv_after_rep.status_code == 200
        assert gv_after_rep.json()["has_vocab"] is False

        # Re-transcribe & re-extract then verify DELETE removes transcript + vocab rows too
        client.post(f"/api/audio-trimmer/items/{item_id}/transcribe", json={"force": True})
        client.post(f"/api/audio-trimmer/items/{item_id}/extract-vocab", json={"force": True})
        assert client.delete(f"/api/audio-trimmer/items/{item_id}").status_code == 200
        created_ids.remove(item_id)
        with get_db() as conn:
            leftover = conn.execute("SELECT 1 FROM trimmed_audio_transcripts WHERE audio_item_id = ?", (item_id,)).fetchone()
            assert leftover is None
            leftover_vocab = conn.execute("SELECT 1 FROM trimmed_audio_vocab WHERE audio_item_id = ?", (item_id,)).fetchone()
            assert leftover_vocab is None

        # 6. Verify interactive transcript, drag selection, sentence save, cross-tab sync, level pills & B2+ modal markup
        ui_html = client.get("/audio-trimmer/").text
        for tok in (
            "btn-transcribe",
            "data-transcript-toggle",
            "data-follow-id",
            "findWordIndexAtTime",
            "playAudioSlice",
            "startNaturalRepeatLoop",
            "handleTranscriptDragSelection",
            "data-save-seg-card",
            "data-wp-save-sentence",
            "saveFullSentenceToClips",
            "de_coach_clips_updated",
            "vocab_documents_updated",
            "/api/translate/quick",
            "/api/tts?text=",
            "×3",
            "×5",
            "×6",
            "∞",
            'data-wp-save-clip="0"',
            'data-wp-save-clip="1"',
            "📋 للحافظة",
            "★ مميز جداً",
            "/api/clips",
            "saveWordToCoachClips",
            "german_clips_updated",
            "data-extract-b2-id",
            "/vocab",
            "/extract-vocab",
            'data-at-lvl="all"',
            'data-at-lvl="b2plus"',
            'data-at-lvl="C1"',
            'data-at-lvl="B2"',
            'data-at-lvl="B1+"',
            'id="at-b2-sort-toggle"',
            'id="at-b2-modal"',
            "data-at-b2-cb",
            "data-at-b2-speak",
            "data-at-b2-clip",
            "/api/b2-extractor/create-document",
            "/api/b2-extractor/export",
            "تصدير CSV (Excel)",
            "تصدير TXT",
            "cleanB2WordForTts",
        ):
            assert tok in ui_html

        # 7. Also verify Vocab Tutor index.html has B1+/B2/C1 level filter pills, sort toggle, and per-word clips buttons
        vocab_html = client.get("/").text
        for vtok in (
            'id="b2-level-filter-group"',
            'data-b2-lvl-filter="b2plus"',
            'id="b2-sort-toggle-btn"',
            "data-b2-clip-idx",
            "de_coach_clips_updated",
        ):
            assert vtok in vocab_html
    finally:
        for cid in list(created_ids):
            client.delete(f"/api/audio-trimmer/items/{cid}")


def test_rotation_pool_includes_super_starred_and_full_sentence_clips(tmp_path):
    """Tests that rotation-pool includes is_special=1 clips under source='starred' and recognizes full sentences with 0 API calls."""
    import sqlite3
    from app.services import review_generator as rg_mod

    coach_db = tmp_path / "coach_sync.db"
    c = sqlite3.connect(str(coach_db))
    c.execute(
        """
        CREATE TABLE clips (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            arabic_meaning TEXT DEFAULT '',
            examples_json TEXT DEFAULT '[]',
            usage_meta_json TEXT DEFAULT '{}',
            is_special INTEGER DEFAULT 0
        )
        """
    )
    c.execute(
        "INSERT INTO clips (text, arabic_meaning, is_special) VALUES (?, ?, ?)",
        ("der Vorbehalt", "التحفظ", 1),
    )
    c.execute(
        "INSERT INTO clips (text, arabic_meaning, is_special) VALUES (?, ?, ?)",
        ("Wenn Eltern ihre Kinder zu etwas zwingen, ist das falsch.", "إذا أجبر الآباء أطفالهم على شيء فهذا خطأ.", 1),
    )
    c.execute(
        "INSERT INTO clips (text, arabic_meaning, is_special) VALUES (?, ?, ?)",
        ("das Vorbild", "القدوة", 0),
    )
    c.commit()
    c.close()

    with get_db() as conn:
        first_doc = conn.execute("SELECT id FROM documents ORDER BY id ASC LIMIT 1").fetchone()
    doc_id = int(first_doc["id"])

    starred_pool = rg_mod.get_rotation_pool(doc_id=doc_id, source="starred", coach_db_path=coach_db)
    by_word_star = {it["word_de"]: it for it in starred_pool["items"]}
    assert "der Vorbehalt" in by_word_star
    assert by_word_star["der Vorbehalt"]["needs_sentence"] is True
    full_sent = "Wenn Eltern ihre Kinder zu etwas zwingen, ist das falsch."
    assert full_sent in by_word_star
    assert by_word_star[full_sent]["needs_sentence"] is False
    assert by_word_star[full_sent]["sentence_de"] == full_sent
    assert by_word_star[full_sent]["sentence_ar"] == "إذا أجبر الآباء أطفالهم على شيء فهذا خطأ."
    # Non-starred clip must NOT appear in source='starred'
    assert "das Vorbild" not in by_word_star

    clip_pool = rg_mod.get_rotation_pool(doc_id=doc_id, source="clipboard", coach_db_path=coach_db)
    by_word_clip = {it["word_de"]: it for it in clip_pool["items"]}
    assert "das Vorbild" in clip_pool["items"][0]["word_de"] or "das Vorbild" in by_word_clip
    assert by_word_clip[full_sent]["needs_sentence"] is False


def test_playlist_url_validation_preview_dedup_sequential_worker_429_and_cancel(client, tmp_path, monkeypatch):
    """Tests Phase A front button + Phase B playlist URL validation, Mix rejection, dedup, sequential queue, raw deletion, 429 resilience, resume-pending, and cancel."""
    import math
    import struct
    import time
    import wave
    from app.services import audio_trimmer as at_mod

    trimmer_dir = tmp_path / "trimmer_pl_store"
    trimmer_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AUDIO_TRIMMER_DIR", str(trimmer_dir))
    monkeypatch.setattr(at_mod, "PLAYLIST_DOWNLOAD_DELAY_SEC", 0.0)

    # 1. URL & Mix validation + canonical ID equivalence
    assert at_mod.extract_youtube_video_id("https://youtu.be/AbCdEfGhI12") == "AbCdEfGhI12"
    assert at_mod.extract_youtube_video_id("https://www.youtube.com/watch?v=AbCdEfGhI12&list=PL123456") == "AbCdEfGhI12"
    assert at_mod.extract_youtube_video_id("https://evil.com/watch?v=AbCdEfGhI12") == ""

    bad_domain = client.post("/api/audio-trimmer/playlist-preview", json={"url": "https://notyoutube.example/playlist?list=PL123456"})
    assert bad_domain.status_code == 400
    bad_mix = client.post("/api/audio-trimmer/playlist-preview", json={"url": "https://www.youtube.com/watch?v=AbCdEfGhI12&list=RDAbCdEfGhI12"})
    assert bad_mix.status_code == 400
    assert "Mix" in bad_mix.json()["detail"]

    # Build a synthetic WAV template
    sr = 16000
    pcm = (
        [int(9000 * math.sin(2 * math.pi * 440.0 * i / sr)) for i in range(int(sr * 1.2))]
        + ([0] * int(sr * 2.2))
        + [int(8000 * math.sin(2 * math.pi * 330.0 * i / sr)) for i in range(int(sr * 1.0))]
    )
    tpl_wav = tmp_path / "pl_tpl.wav"
    with wave.open(str(tpl_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * len(pcm), *pcm))
    wav_bytes = tpl_wav.read_bytes()

    created_ids = []
    try:
        # Seed 1 existing library video ("ExistVid123") via shortened youtu.be URL
        def fake_dl(url, dest_dir, file_stem):
            p = dest_dir / f"{file_stem}.wav"
            p.write_bytes(wav_bytes)
            vid = at_mod.extract_youtube_video_id(url) or "Vid"
            return p, f"Title {vid}"

        monkeypatch.setattr(at_mod, "download_youtube_audio", fake_dl)
        seed_res = client.post(
            "/api/audio-trimmer/process-youtube",
            json={"url": "https://youtu.be/ExistVid123", "min_silence_sec": 1.5, "keep_silence_sec": 0.6, "noise_db": -35},
        )
        assert seed_res.status_code == 200
        created_ids.append(seed_res.json()["id"])

        # 2. Fast flat playlist preview deduplicates & filters deleted/live entries
        monkeypatch.setattr(
            at_mod,
            "_extract_flat_playlist_info",
            lambda _u: {
                "title": "Goethe B2 Testbuch",
                "entries": [
                    {"id": "ExistVid123", "title": "Modelltest 0 (Already)", "duration": 1800},
                    {"id": "NewVidA1111", "title": "Modelltest 1", "duration": 1495},
                    {"id": "NewVidB2222", "title": "Modelltest 2", "duration": 1220},
                    {"id": "DeletedVid0", "title": "[Deleted video]", "duration": None},
                    {"id": "LiveVid0000", "title": "Live Stream", "is_live": True},
                ],
            },
        )
        prev = client.post("/api/audio-trimmer/playlist-preview", json={"url": "https://www.youtube.com/playlist?list=PLGoetheB2Test"})
        assert prev.status_code == 200
        pdata = prev.json()
        assert pdata["playlist_title"] == "Goethe B2 Testbuch"
        by_vid = {e["video_id"]: e for e in pdata["entries"]}
        assert by_vid["ExistVid123"]["already_in_library"] is True
        assert by_vid["ExistVid123"]["existing_item_id"] == created_ids[0]
        assert by_vid["NewVidA1111"]["already_in_library"] is False
        assert by_vid["NewVidA1111"]["selectable"] is True
        assert by_vid["DeletedVid0"]["selectable"] is False
        assert by_vid["LiveVid0000"]["selectable"] is False

        # 3. Sequential worker: delete_raw_after_trim=True + Groq 429 on #1 does NOT stop #2!
        whisper_calls = []

        def fake_transcribe_429(item_id, force=False, model="whisper-large-v3-turbo"):
            whisper_calls.append(item_id)
            raise RuntimeError("تم الوصول للحد المؤقت لخدمة تفريغ الصوت Groq Whisper (429)")

        monkeypatch.setattr(at_mod, "transcribe_trimmed_audio", fake_transcribe_429)

        job_res = client.post(
            "/api/audio-trimmer/playlist-jobs",
            json={
                "playlist_title": "Goethe B2 Testbuch",
                "videos": [
                    {"video_id": "NewVidA1111", "url": "https://www.youtube.com/watch?v=NewVidA1111", "title": "Modelltest 1"},
                    {"video_id": "NewVidB2222", "url": "https://www.youtube.com/watch?v=NewVidB2222", "title": "Modelltest 2"},
                ],
                "run_trim": True,
                "run_transcribe": True,
                "run_extract_vocab": True,
                "delete_raw_after_trim": True,
                "min_silence_sec": 1.5,
                "keep_silence_sec": 0.6,
                "noise_db": -35,
            },
        )
        assert job_res.status_code == 200
        job_id = job_res.json()["id"]
        if at_mod._PLAYLIST_ACTIVE_THREAD:
            at_mod._PLAYLIST_ACTIVE_THREAD.join(timeout=20)

        done_job = client.get(f"/api/audio-trimmer/playlist-jobs/{job_id}").json()
        assert done_job["status"] == "completed_with_pending"
        assert done_job["pending_count"] == 2
        assert done_job["failed_count"] == 0
        # Whisper called ONLY ONCE (on #1); #2 skipped Groq immediately after 429 flag!
        assert len(whisper_calls) == 1

        new_item_ids = [it["audio_item_id"] for it in done_job["items"]]
        assert all(iid is not None for iid in new_item_ids)
        created_ids.extend(new_item_ids)

        # Verify raw files deleted, trimmed MP3s intact, and /reprocess returns clean 400 (NEVER 500)
        items_list = client.get("/api/audio-trimmer/items").json()["items"]
        items_by_id = {x["id"]: x for x in items_list}
        for nid in new_item_ids:
            row = items_by_id[nid]
            assert row["has_raw_file"] is False
            assert row["pending_stage"] == "transcript"
            assert (trimmer_dir / row["output_filename"]).is_file()
            assert not (trimmer_dir / row["original_filename"]).exists()
            rep_err = client.post(f"/api/audio-trimmer/items/{nid}/reprocess", json={"min_silence_sec": 2.0, "keep_silence_sec": 0.7, "noise_db": -35})
            assert rep_err.status_code == 400

        # 4. Resume pending clears pending_stage when Groq recovers
        def fake_transcribe_ok(item_id, force=False, model="whisper-large-v3-turbo"):
            with get_db() as conn:
                conn.execute("UPDATE trimmed_audio_files SET pending_stage = '' WHERE id = ?", (item_id,))
            return {"has_transcript": True, "full_text": "Die Maßnahme ist wichtig.", "segments": [], "words": []}

        def fake_extract_ok(item_id, force=False, levels=None):
            with get_db() as conn:
                conn.execute("UPDATE trimmed_audio_files SET pending_stage = '' WHERE id = ?", (item_id,))
            return {"has_vocab": True, "items": [], "total_extracted": 0}

        monkeypatch.setattr(at_mod, "transcribe_trimmed_audio", fake_transcribe_ok)
        monkeypatch.setattr(at_mod, "extract_vocab_for_trimmed_audio", fake_extract_ok)

        res_pending = client.post("/api/audio-trimmer/items/resume-pending")
        assert res_pending.status_code == 200
        if at_mod._PLAYLIST_ACTIVE_THREAD:
            at_mod._PLAYLIST_ACTIVE_THREAD.join(timeout=20)
        act = client.get("/api/audio-trimmer/playlist-jobs/active").json()
        assert act["pending_resume_count"] == 0
        assert act["job"]["status"] == "completed"

        # 5. Cancellation endpoint stops cleanly
        slow_flag = {"step": 0}

        def slow_dl(url, dest_dir, file_stem):
            slow_flag["step"] += 1
            time.sleep(0.25)
            return fake_dl(url, dest_dir, file_stem)

        monkeypatch.setattr(at_mod, "download_youtube_audio", slow_dl)
        cancel_job = client.post(
            "/api/audio-trimmer/playlist-jobs",
            json={
                "playlist_title": "Cancel Test",
                "videos": [
                    {"video_id": "NewVidC3333", "url": "https://www.youtube.com/watch?v=NewVidC3333", "title": "Cancel 1"},
                    {"video_id": "NewVidD4444", "url": "https://www.youtube.com/watch?v=NewVidD4444", "title": "Cancel 2"},
                ],
                "run_trim": True,
                "run_transcribe": False,
                "run_extract_vocab": False,
            },
        )
        assert cancel_job.status_code == 200
        c_jid = cancel_job.json()["id"]
        c_res = client.post(f"/api/audio-trimmer/playlist-jobs/{c_jid}/cancel")
        assert c_res.status_code == 200
        if at_mod._PLAYLIST_ACTIVE_THREAD:
            at_mod._PLAYLIST_ACTIVE_THREAD.join(timeout=15)
        c_final = client.get(f"/api/audio-trimmer/playlist-jobs/{c_jid}").json()
        assert c_final["status"] == "cancelled"
        for cit in c_final["items"]:
            if cit["audio_item_id"]:
                created_ids.append(cit["audio_item_id"])

        # 6. Verify Phase A front button & Phase B playlist UI markup in served HTML
        ui_html = client.get("/audio-trimmer/").text
        for tok in (
            "data-card-vocab-btn",
            "كلمات B2+ والمستويات",
            "openVocabWithAutoPipeline",
            "src-tab-playlist",
            "pl-chk-transcribe",
            "pl-chk-vocab",
            "pl-chk-delete-raw",
            "btn-preview-playlist",
            "btn-start-playlist-job",
            "btn-cancel-job",
            "btn-resume-pending",
            "/api/audio-trimmer/playlist-preview",
            "/api/audio-trimmer/playlist-jobs",
        ):
            assert tok in ui_html
    finally:
        for cid in list(created_ids):
            client.delete(f"/api/audio-trimmer/items/{cid}")


def test_standalone_clipboard_cards_mode_125_clips_and_contrast(client, tmp_path):
    """
    Verifies Vocab Tutor standalone Clipboard Cards Mode in real Node.js execution:
    - node --check passes cleanly on inline JS
    - Dark & light highlight contrast CSS sets #111827 !important on yellow highlights
    - Fetches /api/clips with cache: 'no-store' and renders ALL 125 clips (NOT capped at 31)
    - Entry via both 'استعراض ككروت في القاموس' and 'مراجعة الحافظة 125'
    - Newest-first order, الكل vs ★ مميز جداً, live search (DE/AR/example), طولي/شبكي toggle
    - Auto-review & 'ابدأ من هنا' iterate active Clipboard Cards and stop cleanly on mode switch
    - Fast-saved clip shows on-demand '✨ إضافة مثال وسياق' without auto-calling enrich on render
    - Cross-tab de_coach_clips_updated auto-sync increments 125 -> 126 live
    - '← العودة للملفات' returns cleanly to previous document without piggyback strips
    """
    import re
    import subprocess
    from pathlib import Path

    index_path = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"
    html = index_path.read_text(encoding="utf-8")

    # 1. Highlight contrast CSS checks (dark drawer + light cards)
    assert "#vocab-clips-drawer .starter-target-mark" in html
    assert "#vocab-clips-drawer .gender-der .starter-target-mark" in html
    assert "background: #fef08a !important;" in html
    assert "background: #fde047 !important;" in html
    assert "color: #111827 !important;" in html

    # 2. Extract inline script and validate syntax via node --check
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    assert len(scripts) >= 1
    script_body = scripts[-1]

    chk = subprocess.run(["node", "--check", "-"], input=script_body, text=True, capture_output=True)
    assert chk.returncode == 0, f"node --check failed:\n{chk.stderr}"

    # 3. Extract all id="..." elements from HTML so lightweight DOM harness mirrors exact DOM
    id_tags = re.findall(r'<([a-zA-Z0-9]+)\b[^>]*\bid="([^"]+)"[^>]*>', html)

    harness_path = tmp_path / "verify_clipboard_cards.js"
    harness_js = r"""
const assert = require('assert');
const vm = require('vm');
const fs = require('fs');

const htmlText = fs.readFileSync(process.argv[2], 'utf8');
const scripts = [...htmlText.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/gi)];
const appScript = scripts[scripts.length - 1][1];

// Build 125 mock clips (newest first id 125..1, 41 special)
let mockClips = [];
for (let id = 125; id >= 1; id--) {
  const isSpecial = id <= 41;
  if (id === 125) {
    mockClips.push({
      id: 125,
      text: 'der Schatten',
      arabic_meaning: 'الظل',
      label: 'من القراءة',
      grammar_explanation: '',
      examples: [{ de: 'Im Schatten des Baumes ist es kühl.', ar: 'في ظل الشجرة الجو بارد.' }],
      synonyms: [],
      synonym_meta: null,
      is_open: false,
      is_special: false,
      usage_meta: {
        usage_schema_version: 7,
        frequency: 'daily',
        context: 'street',
        headword_usage_pct: 92,
        spoken_note: 'تُستخدم يومياً في المحادثات',
        headword_pos: 'noun',
        quick_example: 'Im Schatten des Baumes sitzen wir gern.',
        quick_example_ar: 'نحب الجلوس في ظل الشجرة.',
        street_mode: 'original_is_natural'
      },
      preposition_meta: null,
      deep_explain: null,
    });
  } else if (id === 123) {
    // Card #21-style clip: HAS quick_example & usage_meta, but ZERO synonyms & inflected word
    mockClips.push({
      id: 123,
      text: 'zarter',
      arabic_meaning: 'أرقّ',
      label: 'القراءة: projekt b2',
      grammar_explanation: '',
      examples: [],
      synonyms: [],
      synonym_meta: null,
      is_open: false,
      is_special: false,
      looks_inflected: true,
      has_synonyms: false,
      needs_enrichment: true,
      usage_meta: {
        usage_schema_version: 7,
        frequency: 'medium',
        context: 'work',
        headword_usage_pct: 75,
        spoken_note: 'لوصف الطعام الطري',
        headword_pos: 'adjective',
        quick_example: 'Das Fleisch ist heute besonders zarter und saftig.',
        quick_example_ar: 'اللحم اليوم طري جداً.',
        street_mode: 'original_is_natural'
      },
      preposition_meta: null,
      deep_explain: null,
      surface_form: '',
      rich_card: null,
    });
  } else if (id === 124) {
    // Fast-saved clip from Reader without example or usage_meta
    mockClips.push({
      id: 124,
      text: 'das Tal',
      arabic_meaning: 'الوادي',
      label: 'سريع',
      grammar_explanation: '',
      examples: [],
      synonyms: [],
      synonym_meta: null,
      is_open: false,
      is_special: false,
      usage_meta: null,
      preposition_meta: null,
      deep_explain: null,
    });
  } else {
    mockClips.push({
      id,
      text: `das Wort_${id}`,
      arabic_meaning: `معنى_${id}`,
      label: 'الحافظة',
      grammar_explanation: '',
      examples: [{ de: `Beispielsatz für Wort_${id}.`, ar: `جملة مثال ${id}.` }],
      synonyms: [],
      synonym_meta: null,
      is_open: false,
      is_special: isSpecial,
      usage_meta: {
        usage_schema_version: 7,
        frequency: 'daily',
        context: 'work',
        headword_usage_pct: 80,
        spoken_note: 'شائعة',
        headword_pos: 'noun',
        quick_example: `Wir besprechen Wort_${id} heute.`,
        quick_example_ar: `نناقش كلمة ${id} اليوم.`,
        street_mode: 'original_is_natural'
      },
      preposition_meta: null,
      deep_explain: null,
    });
  }
}

const mockDocWords = Array.from({ length: 31 }, (_, i) => ({
  id: 500 + i,
  document_id: 1,
  page: 1,
  word: `DocWord_${i + 1}`,
  spokenWord: `DocWord_${i + 1}`,
  youglishQuery: `DocWord_${i + 1}`,
  arabic: `كلمة ملف ${i + 1}`,
  synonym: '',
  synonymList: [],
  examples: [],
  perfekt: '',
  praeteritum: '',
  is_verb: false,
  is_learned: false,
  is_review: false,
  is_special: false,
}));

const fetchCalls = [];
const audioPlays = [];

class ClassList {
  constructor(el) { this.el = el; this._set = new Set(); }
  add(...cls) { cls.forEach(c => { if (c) this._set.add(c); }); this.el._syncClass(); }
  remove(...cls) { cls.forEach(c => this._set.delete(c)); this.el._syncClass(); }
  toggle(c, force) {
    if (force === undefined) {
      if (this._set.has(c)) this._set.delete(c); else this._set.add(c);
    } else if (force) this._set.add(c);
    else this._set.delete(c);
    this.el._syncClass();
    return this._set.has(c);
  }
  contains(c) { return this._set.has(c); }
}

class FakeElement {
  constructor(tagName = 'div', id = '') {
    this.tagName = tagName.toUpperCase();
    this.nodeType = 1;
    this.id = id;
    this.attrs = {};
    this.style = {};
    this.children = [];
    this.parentElement = null;
    this.listeners = {};
    this._className = '';
    this.classList = new ClassList(this);
    this._innerHTML = '';
    this._textContent = '';
    this.value = '';
    this.options = [];
    this.disabled = false;
    this.offsetHeight = 40;
    this.offsetWidth = 300;
  }
  _syncClass() { this._className = Array.from(this.classList._set).join(' '); }
  set className(v) {
    this._className = String(v || '');
    this.classList._set = new Set(this._className.split(/\s+/).filter(Boolean));
  }
  get className() { return this._className; }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
    if (k === 'id') this.id = String(v);
    if (k === 'class') this.className = String(v);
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
      if (cur.listeners && cur.listeners._stopProp) break;
      cur = cur.parentElement;
    }
  }
  click() {
    if (typeof this.onclick === 'function') this.onclick({ target: this, preventDefault(){}, stopPropagation(){} });
    this.dispatchEvent({ type: 'click', target: this, preventDefault(){}, stopPropagation(){} });
  }
  focus() {}
  scrollIntoView() {}
  getBoundingClientRect() { return { top: 100, bottom: 200, left: 0, right: 300, width: 300, height: 100 }; }
  closest(sel) {
    const parts = sel.split(',').map(s => s.trim()).filter(Boolean);
    let cur = this;
    while (cur) {
      for (const p of parts) {
        if (matchesSingle(cur, p)) return cur;
      }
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
  let tag = '';
  let id = '';
  const classes = [];
  s = s.replace(/#([a-zA-Z0-9_-]+)/g, (_, i) => { id = i; return ''; });
  s = s.replace(/\.([a-zA-Z0-9_-]+)/g, (_, c) => { classes.push(c); return ''; });
  tag = s.trim().toUpperCase();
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
  // Lightweight tag parser supporting nested tags, attributes, and text for verification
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
const docHead = new FakeElement('head');
const docRoot = new FakeElement('html');
docRoot.appendChild(docHead);
docRoot.appendChild(docBody);

for (const m of htmlText.matchAll(/<([a-zA-Z0-9]+)\b([^>]*\bid="([^"]+)"[^>]*)>/gi)) {
  const el = new FakeElement(m[1], m[3]);
  const clsM = m[2].match(/\bclass="([^"]*)"/i);
  if (clsM) el.className = clsM[1];
  docBody.appendChild(el);
  idMap.set(m[3], el);
}

const winListeners = {};
const docListeners = {};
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

const fakeDocument = {
  body: docBody,
  documentElement: docRoot,
  visibilityState: 'visible',
  getElementById: (id) => idMap.get(id) || null,
  querySelector: (sel) => docBody.querySelector(sel),
  querySelectorAll: (sel) => docBody.querySelectorAll(sel),
  createElement: (tag) => new FakeElement(tag === 'template' ? 'div' : tag),
  createDocumentFragment: () => new FakeElement('fragment'),
  addEventListener: (ev, fn) => { (docListeners[ev] = docListeners[ev] || []).push(fn); },
};

// Patch FakeElement template.content
Object.defineProperty(FakeElement.prototype, 'content', {
  get() {
    const frag = new FakeElement('fragment');
    frag.children = this.children;
    return frag;
  }
});

const flushMicrotasks = () => new Promise(res => setTimeout(res, 20));

const fakeFetch = async (url, opts = {}) => {
  fetchCalls.push({ url: String(url), opts });
  if (String(url).startsWith('/api/clips/')) {
    const mSp = String(url).match(/\/api\/clips\/(\d+)\/special$/);
    if (mSp) {
      const cid = Number(mSp[1]);
      const body = JSON.parse(opts.body || '{}');
      const clip = mockClips.find(c => c.id === cid);
      if (clip) clip.is_special = Boolean(body.is_special);
      return { ok: true, status: 200, json: async () => clip };
    }
    const mExp = String(url).match(/\/api\/clips\/(\d+)\/(?:explain|enrich-rich)$/);
    if (mExp) {
      const cid = Number(mExp[1]);
      const body = JSON.parse(opts.body || '{}');
      const clip = mockClips.find(c => c.id === cid);
      if (clip) {
        if (cid === 123) {
          clip.text = 'zart';
          clip.arabic_meaning = 'رقيق / طري';
          clip.surface_form = 'zarter';
          clip.looks_inflected = false;
          clip.has_synonyms = true;
          clip.needs_enrichment = false;
          clip.synonyms = ['weich', 'sanft'];
          clip.synonym_meta = [
            {
              schema_version: 3,
              word: 'weich',
              meaning_ar: 'ناعم / طري',
              when_short_ar: 'للملمس اللين',
              pos: 'adjective',
              same_pos: true,
              match_pct: 85,
              register: 'both',
              register_label_ar: 'شارع وعمل',
              fits_main_sentence: true,
              swapped_example: 'Das Fleisch ist heute besonders weich und saftig.',
              swapped_example_ar: 'اللحم اليوم ناعم جداً وشهي.',
              own_example: null,
              own_example_ar: null,
              diff_ar: 'أشمل للملمس اللين',
            },
            {
              schema_version: 3,
              word: 'sanft',
              meaning_ar: 'لطيف / رقيق',
              when_short_ar: 'للمشاعر والصوت',
              pos: 'adjective',
              same_pos: true,
              match_pct: 72,
              register: 'both',
              register_label_ar: 'شارع وعمل',
              fits_main_sentence: false,
              swapped_example: null,
              swapped_example_ar: null,
              own_example: 'Sie hat eine sanfte Stimme.',
              own_example_ar: 'لديها صوت رقيق.',
              diff_ar: 'للمشاعر أكثر من الطعام',
            },
          ];
          clip.usage_meta = {
            usage_schema_version: 7,
            frequency: 'daily',
            context: 'street',
            headword_usage_pct: 84,
            spoken_note: 'للطعام والملمس الرقيق',
            headword_pos: 'adjective',
            quick_example: 'Das Fleisch ist heute besonders zart und saftig.',
            quick_example_ar: 'اللحم اليوم طري جداً وشهي.',
            street_mode: 'original_is_natural'
          };
          clip.rich_card = {
            base_word: 'zart',
            base_arabic: 'رقيق / طري',
            surface_form: 'zarter',
            grammar_note: 'Komparativ: zarter',
            synonyms: clip.synonym_meta,
            extra_examples: [
              { level: 'A1', de: 'Das Brot ist zart.', ar: 'الخبز طري.' },
              { level: 'B1', de: 'Wir kochen es zart.', ar: 'نطبخه ليصبح طرياً.' },
            ],
          };
          clip._forceSeen = Boolean(body.force);
        } else {
          clip.synonyms = ['die Schlucht', 'das Flusstal'];
          clip.has_synonyms = true;
          clip.needs_enrichment = false;
          clip.examples = [{ de: 'Wir wandern durch das Tal.', ar: 'نحن نتنزه عبر الوادي.' }];
          clip.usage_meta = {
            usage_schema_version: 7,
            frequency: 'daily',
            context: 'street',
            headword_usage_pct: 88,
            spoken_note: 'كلمة طبيعية',
            headword_pos: 'noun',
            quick_example: 'Wir wandern durch das Tal.',
            quick_example_ar: 'نحن نتنزه عبر الوادي.',
            street_mode: 'original_is_natural'
          };
          clip._forceSeen = Boolean(body.force);
        }
      }
      return { ok: true, status: 200, json: async () => clip };
    }
    const mDel = String(url).match(/\/api\/clips\/(\d+)$/);
    if (mDel && opts.method === 'DELETE') {
      const cid = Number(mDel[1]);
      mockClips = mockClips.filter(c => c.id !== cid);
      return { ok: true, status: 200, json: async () => ({ status: 'success', deleted_id: cid }) };
    }
  }
  if (String(url) === '/api/clips') {
    return { ok: true, status: 200, json: async () => ({ total: mockClips.length, special_total: mockClips.filter(c => c.is_special).length, items: mockClips }) };
  }
  if (String(url) === '/api/documents') {
    return { ok: true, status: 200, json: async () => [{ id: 1, title: 'Werkstatt B2', filename: 'w.txt', file_type: 'seed', total_words: 31, learned_count: 0, review_count: 0 }] };
  }
  if (String(url) === '/api/documents/1/words') {
    return { ok: true, status: 200, json: async () => ({ document: { id: 1, title: 'Werkstatt B2' }, words: mockDocWords }) };
  }
  if (String(url).includes('/enrichment-status')) {
    return { ok: true, status: 200, json: async () => ({ doc_id: 1, state: 'done', pct: 100, total: 31 }) };
  }
  if (String(url).includes('/group-reviews')) {
    return { ok: true, status: 200, json: async () => ({ items: [] }) };
  }
  if (String(url) === '/api/version') {
    return { ok: true, status: 200, json: async () => ({ version: 'v49' }) };
  }
  return { ok: true, status: 200, json: async () => ({}) };
};

class FakeAudio {
  constructor(src) { this.src = src; audioPlays.push(src); }
  play() { return Promise.resolve(); }
  pause() {}
}

const ctx = {
  window: fakeWindow,
  document: fakeDocument,
  localStorage,
  fetch: fakeFetch,
  Audio: FakeAudio,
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

  // 1. Verify initial /api/clips used cache: 'no-store'
  const initClipsFetch = fetchCalls.find(c => c.url === '/api/clips');
  assert(initClipsFetch && initClipsFetch.opts && initClipsFetch.opts.cache === 'no-store', 'Initial /api/clips must use cache: no-store');

  // Verify initial Document 1 has 31 words and ZERO piggyback companion strip
  const cardsEl = idMap.get('cards-container');
  assert.strictEqual(idMap.get('study-word-count-text').textContent, '31 كلمة');
  assert.strictEqual(cardsEl.querySelectorAll('[data-companion-review-slot]').length, 0, 'Piggyback strip must be removed from document cards');

  // 2. Entry point A: Clicking 'مراجعة الحافظة 125' opens ALL 125 standalone clipboard cards!
  assert.strictEqual(idMap.get('rotation-review-count-pill').textContent, '125');
  idMap.get('rotation-review-toggle-btn').click();
  // Simulate hashchange triggered by setting window.location.hash
  for (const fn of (winListeners.hashchange || [])) await fn();
  await flushMicrotasks();

  assert.strictEqual(fakeWindow.location.hash, '#/clipboard');
  assert(!idMap.get('clipboard-mode-bar').classList.contains('hidden'), 'clipboard-mode-bar must be visible');
  assert.strictEqual(idMap.get('study-word-count-text').textContent, '125 كلمة');
  assert.strictEqual(idMap.get('clip-deck-all-count').textContent, '125');
  assert.strictEqual(idMap.get('clip-deck-special-count').textContent, '41');

  const renderedClipCards = cardsEl.querySelectorAll('[data-clip-card]');
  assert.strictEqual(renderedClipCards.length, 125, 'All 125 standalone clipboard cards must render (NOT capped at 31)');
  assert.strictEqual(renderedClipCards[0].getAttribute('data-clip-card'), '125', 'Newest clip #125 must appear first as #1');

  // Ensure ZERO /explain calls happened automatically on render!
  assert.strictEqual(fetchCalls.filter(c => c.url.includes('/explain')).length, 0, 'Zero AI enrich calls allowed on render');

  // Fast-saved clip #124 AND #21-style clip #123 (has example, ZERO synonyms) show on-demand ✨ button
  const card124 = renderedClipCards.find(c => c.getAttribute('data-clip-card') === '124');
  assert(card124 && card124.querySelector('[data-clip-enrich="124"]'), 'Fast-saved clip without example must show on-demand enrich button');
  const card123 = renderedClipCards.find(c => c.getAttribute('data-clip-card') === '123');
  const enrichBtn123 = card123 && card123.querySelector('[data-clip-enrich="123"]');
  assert(enrichBtn123, 'Card with example but empty synonyms (zarter) MUST show enrich button');
  assert(enrichBtn123.textContent.includes('تصحيح للمصدر وإكمال المرادفات'));
  assert(!idMap.get('clip-batch-enrich-btn').classList.contains('hidden'), 'Header batch enrich button must be visible');
  assert.strictEqual(idMap.get('clip-batch-enrich-count').textContent, '125');

  // Clicking on-demand ✨ enriches clip #124 via /enrich-rich with force:true
  card124.querySelector('[data-clip-enrich="124"]').click();
  await flushMicrotasks();
  assert.strictEqual(fetchCalls.filter(c => c.url === '/api/clips/124/enrich-rich').length, 1);

  // Clicking ✨ on #123 (zarter) normalizes headword to zart, renders surface_form badge & synonyms with percentages!
  cardsEl.querySelector('[data-clip-enrich="123"]').click();
  await flushMicrotasks();
  assert.strictEqual(fetchCalls.filter(c => c.url === '/api/clips/123/enrich-rich').length, 1);
  const updatedCard123 = cardsEl.querySelector('[data-clip-card="123"]');
  assert(updatedCard123.textContent.includes('zart'), 'Headword must update to base lemma zart');
  assert(updatedCard123.textContent.includes('من النص: zarter'), 'Must show subtle surface_form pill');
  assert(updatedCard123.textContent.includes('weich') && updatedCard123.textContent.includes('85%'), 'Must render enriched synonyms and similarity %');
  assert(updatedCard123.textContent.includes('تركب هنا') && updatedCard123.textContent.includes('لسياق تاني'));
  assert(!updatedCard123.querySelector('[data-clip-enrich="123"]'), 'Completed card hides enrich button');
  assert.strictEqual(idMap.get('clip-batch-enrich-count').textContent, '123');

  // 3. Test ★ مميز جداً filter pill (41 cards)
  idMap.get('clip-deck-filter-special').click();
  await flushMicrotasks();
  assert.strictEqual(idMap.get('study-word-count-text').textContent, '41 كلمة');
  assert.strictEqual(cardsEl.querySelectorAll('[data-clip-card]').length, 41);

  // Back to الكل (125)
  idMap.get('clip-deck-filter-all').click();
  await flushMicrotasks();
  assert.strictEqual(cardsEl.querySelectorAll('[data-clip-card]').length, 125);

  // 4. Test live search across German word, Arabic meaning, and example text
  const sIn = idMap.get('search-input');
  sIn.value = 'Schatten';
  sIn.dispatchEvent({ type: 'input', target: sIn });
  await flushMicrotasks();
  assert.strictEqual(cardsEl.querySelectorAll('[data-clip-card]').length, 1);
  assert.strictEqual(idMap.get('study-word-count-text').textContent, '1 كلمة');

  // Search by Arabic meaning
  sIn.value = 'الوادي';
  sIn.dispatchEvent({ type: 'input', target: sIn });
  await flushMicrotasks();
  assert.strictEqual(cardsEl.querySelectorAll('[data-clip-card]').length, 1);
  assert.strictEqual(cardsEl.querySelectorAll('[data-clip-card]')[0].getAttribute('data-clip-card'), '124');

  // Search inside example sentence across all 125 cards
  sIn.value = 'Wort_42 heute';
  sIn.dispatchEvent({ type: 'input', target: sIn });
  await flushMicrotasks();
  assert.strictEqual(cardsEl.querySelectorAll('[data-clip-card]').length, 1);
  assert.strictEqual(cardsEl.querySelectorAll('[data-clip-card]')[0].getAttribute('data-clip-card'), '42');
  assert.strictEqual(idMap.get('clip-batch-enrich-count').textContent, '1', 'Header batch count must match filtered visible missing clips');

  // Trigger header sequential batch enrich on visible filtered clip #42 (calls enrich-rich with force:false)
  idMap.get('clip-batch-enrich-btn').click();
  await flushMicrotasks();
  const batchCall42 = fetchCalls.find(c => c.url === '/api/clips/42/enrich-rich');
  assert(batchCall42, 'Header batch enrich must call /api/clips/42/enrich-rich');
  assert.strictEqual(JSON.parse(batchCall42.opts.body).force, false);
  assert(idMap.get('clip-batch-enrich-btn').classList.contains('hidden'), 'Batch button hides when visible targets reach 0');

  // Clear search and test grid vs vertical layout
  idMap.get('clear-search-btn').click();
  await flushMicrotasks();
  assert.strictEqual(cardsEl.querySelectorAll('[data-clip-card]').length, 125);
  idMap.get('view-grid-btn').click();
  await flushMicrotasks();
  assert(cardsEl.className.includes('lg:grid-cols-3'), 'Grid layout must apply 3-column grid');
  idMap.get('view-cards-btn').click();
  await flushMicrotasks();
  assert(cardsEl.className.includes('max-w-[780px]'), 'Vertical layout must restore single-column max-w-[780px]');

  // 4b. Test toolbar ▶ مراجعة تلقائية button and per-card ▶ ابدأ من هنا
  idMap.get('auto-review-toggle-btn').click();
  await flushMicrotasks();
  assert(!idMap.get('auto-review-dock').classList.contains('hidden'), 'Toolbar auto-review toggle must open dock');
  assert.strictEqual(idMap.get('ar-progress-pill').textContent, '1 / 125');
  idMap.get('ar-stop-btn').click();
  await flushMicrotasks();

  // 5. Test Auto-Review ('▶ ابدأ من هنا') on active Clipboard Cards
  const startBtn125 = cardsEl.querySelector('[data-autoreview-from="125"]');
  assert(startBtn125, 'Clipboard card must render start-from-here button');
  startBtn125.click();
  await flushMicrotasks();
  assert(!idMap.get('auto-review-dock').classList.contains('hidden'), 'Auto-review dock must open on clipboard cards');
  assert(audioPlays.some(u => u.includes('Schatten')), 'Auto-review must play TTS for clip #125');

  // 6. Test live auto-sync via de_coach_clips_updated message (125 -> 126)
  mockClips.unshift({
    id: 126,
    text: 'die Zuversicht',
    arabic_meaning: 'الثقة / التفاؤل',
    label: 'من القارئ',
    examples: [],
    synonyms: [],
    is_special: true,
    usage_meta: null,
    preposition_meta: null,
  });
  for (const fn of (winListeners.message || [])) {
    await fn({ origin: 'http://127.0.0.1:8095', data: { type: 'de_coach_clips_updated' } });
  }
  await flushMicrotasks();
  assert.strictEqual(idMap.get('study-word-count-text').textContent, '126 كلمة');
  assert.strictEqual(idMap.get('rotation-review-count-pill').textContent, '126');
  assert.strictEqual(cardsEl.querySelectorAll('[data-clip-card]')[0].getAttribute('data-clip-card'), '126');

  // 6b. Toggle ★ مميز on clip #125 and delete clip #126 cleanly (zero confirm dialog)
  const card125 = cardsEl.querySelector('[data-clip-card="125"]');
  card125.querySelector('[data-clip-toggle-special="125"]').click();
  await flushMicrotasks();
  assert.strictEqual(idMap.get('clip-deck-special-count').textContent, '43');

  const card126 = cardsEl.querySelector('[data-clip-card="126"]');
  card126.querySelector('[data-clip-delete="126"]').click();
  await flushMicrotasks();
  assert.strictEqual(idMap.get('study-word-count-text').textContent, '125 كلمة');
  assert.strictEqual(idMap.get('clip-deck-all-count').textContent, '125');
  assert.strictEqual(cardsEl.querySelectorAll('[data-clip-card]').length, 125);

  // 7. Return cleanly to previous document via '← العودة للملفات'
  idMap.get('clip-deck-back-btn').click();
  for (const fn of (winListeners.hashchange || [])) await fn();
  await flushMicrotasks();
  assert.strictEqual(fakeWindow.location.hash, '#/doc/1');
  assert(idMap.get('clipboard-mode-bar').classList.contains('hidden'), 'clipboard-mode-bar must hide on returning to doc');
  assert.strictEqual(idMap.get('study-word-count-text').textContent, '31 كلمة');

  // 8. Entry point B: From drawer button 'استعراض ككروت في القاموس'
  idMap.get('btn-vocab-clips').click();
  await flushMicrotasks();
  assert(!idMap.get('vocab-clips-drawer').classList.contains('hidden'));
  idMap.get('btn-view-clips-in-dictionary').click();
  for (const fn of (winListeners.hashchange || [])) await fn();
  await flushMicrotasks();
  assert(idMap.get('vocab-clips-drawer').classList.contains('hidden'), 'Drawer must close when opening clipboard cards');
  assert.strictEqual(fakeWindow.location.hash, '#/clipboard');
  assert.strictEqual(cardsEl.querySelectorAll('[data-clip-card]').length, 125);

  console.log('CLIPBOARD_CARDS_E2E_OK');
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    harness_path.write_text(harness_js, encoding="utf-8")
    res = subprocess.run(["node", str(harness_path), str(index_path)], capture_output=True, text=True)
    assert res.returncode == 0, f"Clipboard Cards Node verification failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "CLIPBOARD_CARDS_E2E_OK" in res.stdout


def test_clipboard_multi_meaning_reaudit_and_sequential_audit(client, tmp_path):
    """
    Verifies in real Node.js execution:
    - Main word `extra_meanings_ar` renders crisp `معانٍ أخرى: ... • ...` when non-empty and hides when [].
    - Every synonym renders full multi-meaning ` / ` Arabic without overflow/clipping CSS.
    - Per-card `↻` button renders on ALREADY-enriched cards, calls POST /api/clips/{id}/enrich-rich with force:true,
      fixes poisoned `verdanken` -> `يدين بالفضل لـ`, shows toast & updates `📋 تقرير التصحيحات`.
    - Sequential `🔍 تدقيق الكل (M)` audits unaudited cards 1-by-1, supports `⏹ إيقاف`, handles 429 pause,
      and populates `📋 تقرير التصحيحات`.
    """
    import subprocess
    from pathlib import Path

    index_path = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"
    html = index_path.read_text(encoding="utf-8")

    # CSS anti-clipping and extra meanings styling checks
    assert ".hero-extra-meanings" in html
    assert "white-space: normal;" in html
    assert "overflow-wrap: anywhere;" in html
    assert 'id="clip-batch-audit-btn"' in html
    assert 'id="clip-audit-report-strip"' in html

    harness_path = tmp_path / "verify_multi_audit.js"
    harness_js = r"""
const assert = require('assert');
const vm = require('vm');
const fs = require('fs');

const htmlText = fs.readFileSync(process.argv[2], 'utf8');
const scripts = [...htmlText.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/gi)];
const appScript = scripts[scripts.length - 1][1];

let mockClips = [
  {
    id: 1,
    text: 'verdanken',
    arabic_meaning: 'يُعْتَمَدُ على',
    extra_meanings_ar: [],
    multi_meaning_audited: false,
    has_synonyms: true,
    looks_inflected: false,
    needs_enrichment: false,
    synonyms: ['schulden'],
    synonym_meta: [{
      schema_version: 3, word: 'schulden', meaning_ar: 'مدين بـ', when_short_ar: 'للديون',
      pos: 'verb', same_pos: true, match_pct: 80, register: 'both', register_label_ar: 'شارع وعمل',
      fits_main_sentence: false, swapped_example: null, swapped_example_ar: null,
      own_example: 'Ich schulde dir Dank.', own_example_ar: 'أنا مدين لك بالشكر.', diff_ar: 'مباشر أكثر'
    }],
    examples: [{ de: 'Wir verdanken dem Fortschritt viel.', ar: 'نحن نعتمد على التقدم كثيراً.' }],
    usage_meta: {
      usage_schema_version: 7, frequency: 'medium', context: 'work', headword_usage_pct: 82,
      spoken_note: 'فعل رسمي', headword_pos: 'verb',
      quick_example: 'Wir verdanken dem Fortschritt viel.',
      quick_example_ar: 'نحن نعتمد على التقدم كثيراً.',
      street_mode: 'original_is_natural'
    },
    rich_card: { schema_version: 2, base_word: 'verdanken', base_arabic: 'يُعْتَمَدُ على', extra_examples: [{ level: 'A1', de: 'Ich verdanke dir viel.', ar: 'أعتمد عليك.' }] }
  },
  {
    id: 2,
    text: 'dennoch',
    arabic_meaning: 'مع ذلك',
    extra_meanings_ar: ['بالرغم من ذلك', 'ومع هذا'],
    multi_meaning_audited: true,
    has_synonyms: true,
    looks_inflected: false,
    needs_enrichment: false,
    synonyms: ['trotzdem', 'jedoch'],
    synonym_meta: [
      {
        schema_version: 3, word: 'trotzdem', meaning_ar: 'بالرغم من ذلك / مع ذلك', when_short_ar: 'أكثر في الشارع',
        pos: 'phrase', same_pos: true, match_pct: 90, register: 'street', register_label_ar: 'شارع',
        fits_main_sentence: true, swapped_example: 'Trotzdem fahren viele aufs Land.', swapped_example_ar: 'بالرغم من ذلك يسافر كثيرون للريف.',
        own_example: null, own_example_ar: null, diff_ar: 'يومي شائع'
      },
      {
        schema_version: 3, word: 'jedoch', meaning_ar: 'لكن / غير أن / ومع ذلك', when_short_ar: 'في الكتابة والعمل',
        pos: 'phrase', same_pos: true, match_pct: 82, register: 'work', register_label_ar: 'عمل',
        fits_main_sentence: false, swapped_example: null, swapped_example_ar: null,
        own_example: 'Er kam jedoch zu spät.', own_example_ar: 'لكنه وصل متأخراً.', diff_ar: 'أدبي ورسمي أكثر'
      }
    ],
    examples: [{ de: 'Dennoch fahren viele aufs Land.', ar: 'مع ذلك يسافر كثيرون للريف.' }],
    usage_meta: {
      usage_schema_version: 7, frequency: 'daily', context: 'work', headword_usage_pct: 88,
      spoken_note: 'أداة ربط مهمة في B2', headword_pos: 'phrase',
      quick_example: 'Dennoch fahren viele aufs Land.',
      quick_example_ar: 'مع ذلك يسافر كثيرون للريف.',
      street_mode: 'original_is_natural'
    },
    rich_card: {
      schema_version: 2, schema_v: 2, multi_meaning_audited: true,
      base_word: 'dennoch', base_arabic: 'مع ذلك', extra_meanings_ar: ['بالرغم من ذلك', 'ومع هذا'],
      extra_examples: [{ level: 'A1', de: 'Es regnet, dennoch gehe ich raus.', ar: 'تمطر، ومع ذلك أخرج.' }]
    }
  },
  {
    id: 3,
    text: 'das Tal',
    arabic_meaning: 'الوادي',
    extra_meanings_ar: [],
    multi_meaning_audited: false,
    has_synonyms: true,
    looks_inflected: false,
    needs_enrichment: false,
    synonyms: ['die Senke'],
    synonym_meta: [{
      schema_version: 3, word: 'die Senke', meaning_ar: 'المنخفض / الوهد', when_short_ar: 'أصغر عمقاً',
      pos: 'noun', same_pos: true, match_pct: 75, register: 'work', register_label_ar: 'عمل',
      fits_main_sentence: false, swapped_example: null, swapped_example_ar: null,
      own_example: 'Wasser liegt in der Senke.', own_example_ar: 'الماء في المنخفض.', diff_ar: 'أصغر'
    }],
    examples: [{ de: 'Das Tal ist grün.', ar: 'الوادي أخضر.' }],
    usage_meta: {
      usage_schema_version: 7, frequency: 'medium', context: 'street', headword_usage_pct: 74,
      spoken_note: 'اسم طبيعي', headword_pos: 'noun',
      quick_example: 'Das Tal ist grün.', quick_example_ar: 'الوادي أخضر.',
      street_mode: 'original_is_natural'
    },
    rich_card: { schema_version: 2, base_word: 'das Tal', base_arabic: 'الوادي', extra_examples: [{ level: 'A1', de: 'Das Tal ist tief.', ar: 'الوادي عميق.' }] }
  }
];

class ClassList {
  constructor(el) { this.el = el; this._set = new Set(); }
  add(...cls) { cls.forEach(c => { if (c) this._set.add(c); }); this.el._syncClass(); }
  remove(...cls) { cls.forEach(c => this._set.delete(c)); this.el._syncClass(); }
  toggle(c, force) {
    if (force === undefined) { if (this._set.has(c)) this._set.delete(c); else this._set.add(c); }
    else if (force) this._set.add(c); else this._set.delete(c);
    this.el._syncClass();
    return this._set.has(c);
  }
  contains(c) { return this._set.has(c); }
}

class FakeElement {
  constructor(tagName = 'div', id = '') {
    this.tagName = tagName.toUpperCase(); this.nodeType = 1; this.id = id;
    this.attrs = {}; this.style = {}; this.children = []; this.parentElement = null;
    this.listeners = {}; this._className = ''; this.classList = new ClassList(this);
    this._innerHTML = ''; this._textContent = ''; this.value = ''; this.options = [];
    this.disabled = false; this.offsetHeight = 40; this.offsetWidth = 300;
  }
  _syncClass() { this._className = Array.from(this.classList._set).join(' '); }
  set className(v) { this._className = String(v || ''); this.classList._set = new Set(this._className.split(/\s+/).filter(Boolean)); }
  get className() { return this._className; }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k === 'id') this.id = String(v); if (k === 'class') this.className = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }
  hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k); }
  removeAttribute(k) { delete this.attrs[k]; }
  appendChild(ch) {
    if (ch && ch.tagName === 'FRAGMENT') { for (const c of [...ch.children]) this.appendChild(c); return ch; }
    ch.parentElement = this; this.children.push(ch); return ch;
  }
  remove() { if (this.parentElement) { this.parentElement.children = this.parentElement.children.filter(c => c !== this); this.parentElement = null; } }
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
  dispatchEvent(ev) {
    ev.target = ev.target || this; ev.currentTarget = this;
    if (!ev.preventDefault) ev.preventDefault = () => {};
    if (!ev.stopPropagation) ev.stopPropagation = () => {};
    let cur = this;
    while (cur) { for (const fn of (cur.listeners[ev.type] || [])) fn.call(cur, ev); cur = cur.parentElement; }
  }
  click() { if (typeof this.onclick === 'function') this.onclick({ target: this, preventDefault(){}, stopPropagation(){} }); this.dispatchEvent({ type: 'click', target: this, preventDefault(){}, stopPropagation(){} }); }
  focus() {}
  scrollIntoView() {}
  getBoundingClientRect() { return { top: 100, bottom: 200, left: 0, right: 300, width: 300, height: 100 }; }
  closest(sel) {
    const parts = sel.split(',').map(s => s.trim()).filter(Boolean);
    let cur = this;
    while (cur) { for (const p of parts) { if (matchesSingle(cur, p)) return cur; } cur = cur.parentElement; }
    return null;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  querySelectorAll(sel) {
    const parts = sel.split(',').map(s => s.trim()).filter(Boolean);
    const out = [];
    const walk = (n) => { for (const c of n.children) { if (parts.some(p => matchesDesc(c, p))) out.push(c); walk(c); } };
    walk(this); return out;
  }
  set innerHTML(val) { this._innerHTML = String(val || ''); this.children = []; parseSimpleHTMLInto(this, this._innerHTML); }
  get innerHTML() { return this._innerHTML; }
  set textContent(val) { this._textContent = String(val ?? ''); this._innerHTML = this._textContent; this.children = []; }
  get textContent() { return (this._textContent || '') + this.children.map(c => c.textContent).join(''); }
}

function matchesSingle(el, sel) {
  if (!el || el.nodeType !== 1) return false;
  let s = sel.trim();
  const attrMatches = [];
  s = s.replace(/\[([^\]=]+)(?:="([^"]*)")?\]/g, (_, k, v) => { attrMatches.push([k.trim(), v]); return ''; });
  let id = ''; const classes = [];
  s = s.replace(/#([a-zA-Z0-9_-]+)/g, (_, i) => { id = i; return ''; });
  s = s.replace(/\.([a-zA-Z0-9_-]+)/g, (_, c) => { classes.push(c); return ''; });
  const tag = s.trim().toUpperCase();
  if (tag && el.tagName !== tag) return false;
  if (id && el.id !== id) return false;
  for (const c of classes) if (!el.classList.contains(c)) return false;
  for (const [k, v] of attrMatches) { const actual = el.getAttribute(k); if (actual === null) return false; if (v !== undefined && actual !== v) return false; }
  return true;
}
function matchesDesc(el, sel) { return matchesSingle(el, sel); }
function parseSimpleHTMLInto(parent, html) {
  const stack = [parent]; const tokenRe = /<(\/?)([a-zA-Z0-9]+)([^>]*)>|([^<]+)/g;
  const voidTags = new Set(['INPUT', 'BR', 'HR', 'IMG']); let m;
  while ((m = tokenRe.exec(html)) !== null) {
    if (m[4]) { const top = stack[stack.length - 1]; top._textContent = (top._textContent || '') + m[4]; continue; }
    const isClose = m[1] === '/'; const tag = m[2].toUpperCase(); const attrStr = m[3] || '';
    if (isClose) { for (let i = stack.length - 1; i > 0; i--) { if (stack[i].tagName === tag) { stack.length = i; break; } } continue; }
    const el = new FakeElement(tag); const attrRe = /([a-zA-Z0-9_-]+)(?:="([^"]*)")?/g; let am;
    while ((am = attrRe.exec(attrStr)) !== null) { if (am[1]) el.setAttribute(am[1], am[2] !== undefined ? am[2] : ''); }
    stack[stack.length - 1].appendChild(el); if (el.id) idMap.set(el.id, el);
    if (!voidTags.has(tag) && !attrStr.trim().endsWith('/')) stack.push(el);
  }
}

const idMap = new Map();
const docBody = new FakeElement('body');
const docRoot = new FakeElement('html');
docRoot.appendChild(docBody);
for (const m of htmlText.matchAll(/<([a-zA-Z0-9]+)\b([^>]*\bid="([^"]+)"[^>]*)>/gi)) {
  const el = new FakeElement(m[1], m[3]);
  const clsM = m[2].match(/\bclass="([^"]*)"/i);
  if (clsM) el.className = clsM[1];
  docBody.appendChild(el); idMap.set(m[3], el);
}

const winListeners = {}; const storageMap = new Map();
const localStorage = { getItem: k => storageMap.has(k) ? storageMap.get(k) : null, setItem: (k, v) => storageMap.set(k, String(v)), removeItem: k => storageMap.delete(k) };
const fakeWindow = {
  location: { hash: '#/clipboard', origin: 'http://127.0.0.1:8095', protocol: 'http:', hostname: '127.0.0.1' },
  parent: null, screen: { availWidth: 1280, availHeight: 800 }, scrollY: 0, scrollTo: () => {},
  addEventListener: (ev, fn) => { (winListeners[ev] = winListeners[ev] || []).push(fn); }, open: () => null,
};
fakeWindow.parent = fakeWindow;
const fakeDocument = {
  body: docBody, documentElement: docRoot, visibilityState: 'visible',
  getElementById: id => idMap.get(id) || null,
  querySelector: sel => docBody.querySelector(sel), querySelectorAll: sel => docBody.querySelectorAll(sel),
  createElement: tag => new FakeElement(tag === 'template' ? 'div' : tag),
  createDocumentFragment: () => new FakeElement('fragment'), addEventListener: () => {},
};
Object.defineProperty(FakeElement.prototype, 'content', {
  get() {
    const frag = new FakeElement('fragment');
    frag.children = this.children;
    return frag;
  }
});
const fetchCalls = [];
const flush = () => new Promise(r => setTimeout(r, 25));

const fakeFetch = async (url, opts = {}) => {
  fetchCalls.push({ url: String(url), opts });
  const mExp = String(url).match(/\/api\/clips\/(\d+)\/enrich-rich$/);
  if (mExp) {
    const cid = Number(mExp[1]);
    const body = JSON.parse(opts.body || '{}');
    assert.strictEqual(body.force, true, 'Re-audit and full audit must pass force: true');
    if (cid === 1) {
      const updated = {
        ...mockClips.find(c => c.id === 1),
        arabic_meaning: 'يدين بالفضل لـ',
        extra_meanings_ar: ['يرجع الفضل إلى', 'يعود الفضل لـ'],
        multi_meaning_audited: true,
        synonym_meta: [{
          schema_version: 3, word: 'schulden', meaning_ar: 'يدين بـ / مستحق لـ', when_short_ar: 'للديون والشكر',
          pos: 'verb', same_pos: true, match_pct: 84, register: 'both', register_label_ar: 'شارع وعمل',
          fits_main_sentence: false, swapped_example: null, swapped_example_ar: null,
          own_example: 'Ich schulde dir meinen Dank.', own_example_ar: 'أدين لك بالشكر.', diff_ar: 'للشكر أو المال'
        }],
        rich_card: {
          schema_version: 2, schema_v: 2, multi_meaning_audited: true,
          base_word: 'verdanken', base_arabic: 'يدين بالفضل لـ',
          extra_meanings_ar: ['يرجع الفضل إلى', 'يعود الفضل لـ'],
          extra_examples: [{ level: 'A1', de: 'Ich verdanke dir viel.', ar: 'أدين لك بالكثير.' }]
        },
        audit_diff: {
          changed: true, old_word: 'verdanken', new_word: 'verdanken',
          old_arabic: 'يُعْتَمَدُ على', new_arabic: 'يدين بالفضل لـ'
        }
      };
      mockClips = mockClips.map(c => c.id === 1 ? updated : c);
      return { ok: true, status: 200, json: async () => updated };
    }
    if (cid === 2) {
      const updated = {
        ...mockClips.find(c => c.id === 2),
        audit_diff: { changed: false, old_word: 'dennoch', new_word: 'dennoch', old_arabic: 'مع ذلك', new_arabic: 'مع ذلك' }
      };
      return { ok: true, status: 200, json: async () => updated };
    }
    if (cid === 3) {
      const updated = {
        ...mockClips.find(c => c.id === 3),
        multi_meaning_audited: true,
        extra_meanings_ar: [],
        rich_card: {
          schema_version: 2, schema_v: 2, multi_meaning_audited: true,
          base_word: 'das Tal', base_arabic: 'الوادي', extra_meanings_ar: [],
          extra_examples: [{ level: 'A1', de: 'Das Tal ist tief.', ar: 'الوادي عميق.' }]
        },
        audit_diff: { changed: false, old_word: 'das Tal', new_word: 'das Tal', old_arabic: 'الوادي', new_arabic: 'الوادي' }
      };
      mockClips = mockClips.map(c => c.id === 3 ? updated : c);
      return { ok: true, status: 200, json: async () => updated };
    }
  }
  if (String(url) === '/api/clips') {
    return { ok: true, status: 200, json: async () => ({ total: mockClips.length, special_total: 0, items: mockClips }) };
  }
  if (String(url) === '/api/documents') return { ok: true, status: 200, json: async () => [] };
  if (String(url) === '/api/version') return { ok: true, status: 200, json: async () => ({ version: 'v49' }) };
  return { ok: true, status: 200, json: async () => ({}) };
};

const ctx = {
  window: fakeWindow, document: fakeDocument, localStorage, fetch: fakeFetch,
  Audio: class { play() { return Promise.resolve(); } pause() {} },
  CSS: { escape: s => String(s) }, Node: { ELEMENT_NODE: 1, TEXT_NODE: 3 },
  setTimeout, clearTimeout, setInterval, clearInterval,
  requestAnimationFrame: fn => setTimeout(fn, 0),
  console, Math, Date, JSON, Array, Object, String, Number, Boolean, RegExp, Set, Map, Promise, Error, encodeURIComponent, parseInt, parseFloat, isNaN,
};
ctx.globalThis = ctx;

(async () => {
  vm.runInNewContext(appScript, ctx);
  await flush();

  const cardsEl = idMap.get('cards-container');
  // 1. Verify multi-meaning rendering on #2 dennoch and zero padding on #3 das Tal
  const card2 = cardsEl.querySelector('[data-clip-card="2"]');
  assert(card2 && card2.textContent.includes('معانٍ أخرى:'), 'Main word extra_meanings_ar must render on card');
  assert(card2.textContent.includes('بالرغم من ذلك') && card2.textContent.includes('ومع هذا'));
  assert(card2.textContent.includes('بالرغم من ذلك / مع ذلك'), 'Synonym multi-meaning must render in full');
  assert(card2.textContent.includes('لكن / غير أن / ومع ذلك'), '3-meaning synonym must render in full');

  const card3 = cardsEl.querySelector('[data-clip-card="3"]');
  assert(card3 && !card3.textContent.includes('معانٍ أخرى:'), 'Concrete noun with [] must not render empty extra meanings');

  // 2. Verify EVERY card (even audited #2 and enriched #1) has per-card ↻ re-audit button
  assert(cardsEl.querySelector('[data-clip-reaudit="1"]'), 'Card #1 must have ↻ button');
  assert(cardsEl.querySelector('[data-clip-reaudit="2"]'), 'Already audited card #2 must still have ↻ button');
  assert(cardsEl.querySelector('[data-clip-reaudit="3"]'), 'Card #3 must have ↻ button');

  // 3. Header 🔍 تدقيق الكل (2) counts the 2 unaudited cards (#1 and #3)
  assert(!idMap.get('clip-batch-audit-btn').classList.contains('hidden'));
  assert.strictEqual(idMap.get('clip-batch-audit-count').textContent, '2');

  // 4. Click per-card ↻ on poisoned #1 verdanken -> fixes Arabic & renders extra meanings + toast + report strip
  cardsEl.querySelector('[data-clip-reaudit="1"]').click();
  await flush();
  const updatedCard1 = cardsEl.querySelector('[data-clip-card="1"]');
  assert(updatedCard1.textContent.includes('يدين بالفضل لـ'), 'Must fix poisoned verdanken Arabic');
  assert(updatedCard1.textContent.includes('يرجع الفضل إلى') && updatedCard1.textContent.includes('يعود الفضل لـ'));
  assert(updatedCard1.textContent.includes('يدين بـ / مستحق لـ'));
  assert(idMap.get('app-toast-message').textContent.includes('يدين بالفضل لـ'));
  assert(!idMap.get('clip-audit-report-strip').classList.contains('hidden'), 'Audit report strip must show changed correction');
  assert(idMap.get('clip-audit-report-list').textContent.includes('يُعْتَمَدُ على ← يدين بالفضل لـ'));

  // Remaining unaudited count drops 2 -> 1 (#3 das Tal)
  assert.strictEqual(idMap.get('clip-batch-audit-count').textContent, '1');

  // 5. Click 🔍 تدقيق الكل (1) -> audits remaining unaudited card #3 sequentially with force:true
  idMap.get('clip-batch-audit-btn').click();
  await flush();
  const auditCall3 = fetchCalls.find(c => c.url === '/api/clips/3/enrich-rich');
  assert(auditCall3, 'Sequential audit must call /api/clips/3/enrich-rich');
  assert.strictEqual(JSON.parse(auditCall3.opts.body).force, true);
  // Once all 3 are audited, count shows 3 (fresh pass option)
  assert.strictEqual(idMap.get('clip-batch-audit-count').textContent, '3');

  // 6. Test fresh pass 🔍 تدقيق الكل with ⏹ إيقاف mid-run stops cleanly
  const stopBtn = idMap.get('clip-batch-stop-btn');
  idMap.get('clip-batch-audit-btn').click();
  await new Promise(r => setTimeout(r, 30));
  assert(!stopBtn.classList.contains('hidden'), 'Stop button must show during sequential audit');
  assert(idMap.get('clip-batch-progress-text').textContent.includes('جاري التدقيق'), 'Progress text must show Arabic audit counter');
  stopBtn.click();
  await new Promise(r => setTimeout(r, 150));
  assert(stopBtn.classList.contains('hidden'), 'Stop button must hide cleanly after cancelling');

  console.log('CLIPBOARD_MULTI_AUDIT_E2E_OK');
})().catch((err) => { console.error(err); process.exit(1); });
"""
    harness_path.write_text(harness_js, encoding="utf-8")
    res = subprocess.run(["node", str(harness_path), str(index_path)], capture_output=True, text=True)
    assert res.returncode == 0, f"Multi-meaning audit Node verification failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "CLIPBOARD_MULTI_AUDIT_E2E_OK" in res.stdout


def test_idiom_lookup_cache_healing_and_add_from_clipboard(client, monkeypatch):
    """Verifies 0ms German idiom lookup, poisoned cache bypass/healing, multi-word Groq routing, and add-from-clipboard self-healing."""
    from unittest.mock import AsyncMock, patch
    from app.db import _translation_cache_key, context_translation_cache_key, get_db
    from app.services import fast_media as fm

    sent = "Kaum jemand möchte den ganzen Tag allein vor sich hinarbeiten."
    ck, norm_w, norm_s = context_translation_cache_key("vor sich hinarbeiten.", sent)
    with get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO translation_cache (text_lower, source_text, arabic_translation) VALUES (?, ?, ?)",
            (_translation_cache_key("vor sich hinarbeiten", "de", "ar"), "vor sich hinarbeiten", "العمل تجاه نفسك"),
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO context_word_translations
            (cache_key, word, sentence_hash, context_meaning_ar, other_meanings_ar, lemma, provider)
            VALUES (?, ?, ?, ?, '', ?, 'groq')
            """,
            (ck, norm_w, norm_s, "يعمل مقدمًا", "vor|hinarbeiten"),
        )

    try:
        # 1. Poisoned translation_cache + context_word_translations MUST be bypassed/healed immediately
        r1 = client.post("/api/translate/quick", json={"text": "vor sich hinarbeiten"})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["arabic_meaning"] == "يعمل في صمت بمفرده"
        assert d1["save_word"] == "vor sich hinarbeiten"

        r2 = client.post("/api/translate/quick", json={"text": "vor sich hinarbeiten.", "context_sentence": sent})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["arabic_meaning"] == "يعمل في صمت بمفرده"
        assert "vor|" not in (d2.get("display_lemma") or "").lower()

        # 2. Uncurated German multi-word idiom without external context prefers Groq idiom translation before literal gtx
        async def fake_groq_idiom(word: str, ctx_sent: str):
            return {
                "display_lemma": "über den Tellerrand schauen",
                "lemma": "über den Tellerrand schauen",
                "meaning_in_context": "يفكر خارج الصندوق / ينظر بآفاق أوسع",
                "context_meaning_ar": "يفكر خارج الصندوق / ينظر بآفاق أوسع",
                "other_meanings": ["يتجاوز الحدود الضيقة"],
            }

        monkeypatch.setattr(fm, "_call_groq_context_meaning", AsyncMock(side_effect=fake_groq_idiom))
        r3 = client.post("/api/translate/quick", json={"text": "über den Tellerrand schauen"})
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["arabic_meaning"] == "يفكر خارج الصندوق / ينظر بآفاق أوسع"
        assert d3["provider"] == "groq"
        assert d3["source"] == "groq_idiom"

        # 3. /api/vocab/add-from-clipboard heals poisoned literal Arabic before saving into vocabulary_words (0 Gemini calls)
        with patch(
            "app.services.usage_analyzer.enrich_usage_batch_ai",
            side_effect=AssertionError("Gemini usage enrichment must not run!"),
        ), patch(
            "app.services.preposition_analyzer.enrich_preposition_batch_ai",
            side_effect=AssertionError("Gemini prep enrichment must not run!"),
        ):
            r4 = client.post(
                "/api/vocab/add-from-clipboard",
                json={
                    "text": "vor sich hinarbeiten",
                    "arabic": "العمل تجاه نفسك",
                    "is_special": True,
                    "usage_meta": {
                        "frequency": "medium",
                        "context": "work",
                        "headword_usage_pct": 70,
                        "spoken_note": "تعبير شائع في العمل",
                        "street_mode": "original_is_natural",
                        "quick_example": "Er arbeitet vor sich hin.",
                        "quick_example_ar": "يعمل بمفرده في صمت.",
                    },
                    "preposition_meta": {
                        "has_preposition": False,
                        "is_reflexive": False,
                        "usage_mode": "direct_only",
                        "items": [],
                        "pattern_tip_ar": None,
                    },
                },
            )
        assert r4.status_code == 200
        d4 = r4.json()
        assert d4["word"]["word"] == "vor sich hinarbeiten"
        assert d4["word"]["arabic"] == "يعمل في صمت بمفرده"
    finally:
        with get_db() as conn:
            conn.execute("DELETE FROM context_word_translations")
            conn.execute("DELETE FROM translation_cache")


def test_clipboard_batch_chunk_audit_and_tpm_429_resume_e2e(tmp_path):
    """Verifies in Node.js that popup lookup skips poisoned cache and bulk audit uses /api/clips/enrich-rich-batch with TPM 429 countdown auto-resume."""
    import subprocess
    from pathlib import Path

    index_path = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"
    harness_path = tmp_path / "verify_batch_resume.js"
    harness_js = r"""
const assert = require('assert');
const vm = require('vm');
const fs = require('fs');

const htmlText = fs.readFileSync(process.argv[2], 'utf8');
const scripts = [...htmlText.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/gi)];
const rawScript = scripts[scripts.length - 1][1];
const appScript = rawScript
  .replace(
    'async function fetchMeaningForPopup(',
    'window.__fetchPopupMeaning = async function fetchMeaningForPopup('
  )
  .replace(
    /\}\)\(\);\s*$/,
    'window.__testHooks = { isPoisonedLiteralAr, clipNeedsMultiMeaningAudit, fetchMeaningForPopup: (...a) => window.__fetchPopupMeaning(...a) }; })();'
  );

let mockClips = [
  { id: 1, text: 'vor sich hinarbeiten', arabic_meaning: 'العمل تجاه نفسك', multi_meaning_audited: true, has_synonyms: true, looks_inflected: false, needs_enrichment: false, synonyms: ['allein'], examples: [{ de: 'x', ar: 'y' }], usage_meta: { quick_example: 'x' }, rich_card: { schema_v: 2, multi_meaning_audited: true, extra_examples: [{ level: 'B2', de: 'x', ar: 'y' }] } },
  { id: 2, text: 'verdanken', arabic_meaning: 'يُعْتَمَدُ على', multi_meaning_audited: false, has_synonyms: true, looks_inflected: false, needs_enrichment: false, synonyms: ['schulden'], examples: [{ de: 'x', ar: 'y' }], usage_meta: { quick_example: 'x' }, rich_card: { schema_v: 2, extra_examples: [{ level: 'A1', de: 'x', ar: 'y' }] } },
  { id: 3, text: 'dennoch', arabic_meaning: 'مع ذلك', multi_meaning_audited: false, has_synonyms: false, looks_inflected: false, needs_enrichment: true, synonyms: [], examples: [] },
  { id: 4, text: 'auf der Hand liegen', arabic_meaning: 'على اليد يقع', multi_meaning_audited: false, has_synonyms: false, looks_inflected: false, needs_enrichment: true, synonyms: [], examples: [] }
];

class ClassList {
  constructor(el) { this.el = el; this._set = new Set(); }
  add(...cls) { cls.forEach(c => { if (c) this._set.add(c); }); this.el._syncClass(); }
  remove(...cls) { cls.forEach(c => this._set.delete(c)); this.el._syncClass(); }
  toggle(c, force) {
    if (force === undefined) { if (this._set.has(c)) this._set.delete(c); else this._set.add(c); }
    else if (force) this._set.add(c); else this._set.delete(c);
    this.el._syncClass();
    return this._set.has(c);
  }
  contains(c) { return this._set.has(c); }
}

class FakeElement {
  constructor(tagName = 'div', id = '') {
    this.tagName = tagName.toUpperCase(); this.nodeType = 1; this.id = id;
    this.attrs = {}; this.style = {}; this.children = []; this.parentElement = null;
    this.listeners = {}; this._className = ''; this.classList = new ClassList(this);
    this._innerHTML = ''; this._textContent = ''; this.value = ''; this.options = [];
    this.disabled = false; this.offsetHeight = 40; this.offsetWidth = 300;
  }
  _syncClass() { this._className = Array.from(this.classList._set).join(' '); }
  set className(v) { this._className = String(v || ''); this.classList._set = new Set(this._className.split(/\s+/).filter(Boolean)); }
  get className() { return this._className; }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k === 'id') this.id = String(v); if (k === 'class') this.className = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }
  hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k); }
  removeAttribute(k) { delete this.attrs[k]; }
  appendChild(ch) { if (ch && ch.tagName === 'FRAGMENT') { for (const c of [...ch.children]) this.appendChild(c); return ch; } ch.parentElement = this; this.children.push(ch); return ch; }
  remove() { if (this.parentElement) { this.parentElement.children = this.parentElement.children.filter(c => c !== this); this.parentElement = null; } }
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
  dispatchEvent(ev) { ev.target = ev.target || this; ev.currentTarget = this; if (!ev.preventDefault) ev.preventDefault = () => {}; if (!ev.stopPropagation) ev.stopPropagation = () => {}; let cur = this; while (cur) { for (const fn of (cur.listeners[ev.type] || [])) fn.call(cur, ev); cur = cur.parentElement; } }
  click() { if (typeof this.onclick === 'function') this.onclick({ target: this, preventDefault(){}, stopPropagation(){} }); this.dispatchEvent({ type: 'click', target: this, preventDefault(){}, stopPropagation(){} }); }
  focus() {}
  scrollIntoView() {}
  getBoundingClientRect() { return { top: 100, bottom: 200, left: 0, right: 300, width: 300, height: 100 }; }
  closest(sel) { const parts = sel.split(',').map(s => s.trim()).filter(Boolean); let cur = this; while (cur) { for (const p of parts) { if (matchesSingle(cur, p)) return cur; } cur = cur.parentElement; } return null; }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  querySelectorAll(sel) { const parts = sel.split(',').map(s => s.trim()).filter(Boolean); const out = []; const walk = (n) => { for (const c of n.children) { if (parts.some(p => matchesDesc(c, p))) out.push(c); walk(c); } }; walk(this); return out; }
  set innerHTML(val) { this._innerHTML = String(val || ''); this.children = []; parseSimpleHTMLInto(this, this._innerHTML); }
  get innerHTML() { return this._innerHTML; }
  set textContent(val) { this._textContent = String(val ?? ''); this._innerHTML = this._textContent; this.children = []; }
  get textContent() { return (this._textContent || '') + this.children.map(c => c.textContent).join(''); }
}

function matchesSingle(el, sel) {
  if (!el || el.nodeType !== 1) return false;
  let s = sel.trim();
  const attrMatches = [];
  s = s.replace(/\[([^\]=]+)(?:="([^"]*)")?\]/g, (_, k, v) => { attrMatches.push([k.trim(), v]); return ''; });
  let id = ''; const classes = [];
  s = s.replace(/#([a-zA-Z0-9_-]+)/g, (_, i) => { id = i; return ''; });
  s = s.replace(/\.([a-zA-Z0-9_-]+)/g, (_, c) => { classes.push(c); return ''; });
  const tag = s.trim().toUpperCase();
  if (tag && el.tagName !== tag) return false;
  if (id && el.id !== id) return false;
  for (const c of classes) if (!el.classList.contains(c)) return false;
  for (const [k, v] of attrMatches) { const actual = el.getAttribute(k); if (actual === null) return false; if (v !== undefined && actual !== v) return false; }
  return true;
}
function matchesDesc(el, sel) { return matchesSingle(el, sel); }
function parseSimpleHTMLInto(parent, html) {
  const stack = [parent]; const tokenRe = /<(\/?)([a-zA-Z0-9]+)([^>]*)>|([^<]+)/g;
  const voidTags = new Set(['INPUT', 'BR', 'HR', 'IMG']); let m;
  while ((m = tokenRe.exec(html)) !== null) {
    if (m[4]) { const top = stack[stack.length - 1]; top._textContent = (top._textContent || '') + m[4]; continue; }
    const isClose = m[1] === '/'; const tag = m[2].toUpperCase(); const attrStr = m[3] || '';
    if (isClose) { for (let i = stack.length - 1; i > 0; i--) { if (stack[i].tagName === tag) { stack.length = i; break; } } continue; }
    const el = new FakeElement(tag); const attrRe = /([a-zA-Z0-9_-]+)(?:="([^"]*)")?/g; let am;
    while ((am = attrRe.exec(attrStr)) !== null) { if (am[1]) el.setAttribute(am[1], am[2] !== undefined ? am[2] : ''); }
    stack[stack.length - 1].appendChild(el); if (el.id) idMap.set(el.id, el);
    if (!voidTags.has(tag) && !attrStr.trim().endsWith('/')) stack.push(el);
  }
}

const idMap = new Map();
const docBody = new FakeElement('body');
const docRoot = new FakeElement('html');
docRoot.appendChild(docBody);
for (const m of htmlText.matchAll(/<([a-zA-Z0-9]+)\b([^>]*\bid="([^"]+)"[^>]*)>/gi)) {
  const el = new FakeElement(m[1], m[3]);
  const clsM = m[2].match(/\bclass="([^"]*)"/i);
  if (clsM) el.className = clsM[1];
  docBody.appendChild(el); idMap.set(m[3], el);
}

const storageMap = new Map();
storageMap.set('quickTransCache_v1', JSON.stringify({
  'vor sich hinarbeiten|': { german: 'vor sich hinarbeiten', arabic: 'العمل تجاه نفسك', context_meaning_ar: 'العمل تجاه نفسك' }
}));
const localStorage = { getItem: k => storageMap.has(k) ? storageMap.get(k) : null, setItem: (k, v) => storageMap.set(k, String(v)), removeItem: k => storageMap.delete(k) };
const fakeWindow = {
  location: { hash: '#/clipboard', origin: 'http://127.0.0.1:8095', protocol: 'http:', hostname: '127.0.0.1' },
  parent: null, screen: { availWidth: 1280, availHeight: 800 }, scrollY: 0, scrollTo: () => {},
  addEventListener: () => {}, open: () => null,
};
fakeWindow.parent = fakeWindow;
const fakeDocument = {
  body: docBody, documentElement: docRoot, visibilityState: 'visible',
  getElementById: id => idMap.get(id) || null,
  querySelector: sel => docBody.querySelector(sel), querySelectorAll: sel => docBody.querySelectorAll(sel),
  createElement: tag => new FakeElement(tag === 'template' ? 'div' : tag),
  createDocumentFragment: () => new FakeElement('fragment'), addEventListener: () => {},
};
Object.defineProperty(FakeElement.prototype, 'content', {
  get() { const f = new FakeElement('fragment'); f.children = this.children; return f; }
});

const batchCalls = [];
const translateCalls = [];
const makeDone = (id, word, ar) => ({
  id, text: word, arabic_meaning: ar, extra_meanings_ar: [], multi_meaning_audited: true, has_synonyms: true,
  looks_inflected: false, needs_enrichment: false, synonyms: ['syn'],
  examples: [{ de: word, ar }], usage_meta: { quick_example: word, quick_example_ar: ar },
  rich_card: { schema_v: 2, multi_meaning_audited: true, base_word: word, base_arabic: ar, extra_examples: [{ level: 'B2', de: word, ar }] },
  audit_diff: { changed: true, old_word: word, new_word: word, old_arabic: mockClips.find(x => x.id === id).arabic_meaning, new_arabic: ar },
});

const fakeFetch = async (url, opts = {}) => {
  if (String(url) === '/api/clips/enrich-rich-batch') {
    const body = JSON.parse(opts.body || '{}');
    batchCalls.push(body);
    if (batchCalls.length === 1) {
      assert.deepStrictEqual(body.clip_ids, [4, 3, 2, 1], 'First batch call must send all 4 visible cards (newest-first, including poisoned #1)');
      const u4 = makeDone(4, 'auf der Hand liegen', 'بديهي / واضح تماماً');
      const u3 = makeDone(3, 'dennoch', 'مع ذلك');
      mockClips = mockClips.map(c => (c.id === 4 ? u4 : (c.id === 3 ? u3 : c)));
      return {
        ok: true, status: 200,
        json: async () => ({ items: [u4, u3], processed_count: 2, remaining_ids: [2, 1], rate_limited: true, retry_after_sec: 4, limit_type: 'tpm' })
      };
    }
    assert.deepStrictEqual(body.clip_ids, [2, 1], 'Resume batch call must send exact remaining_ids [2, 1]');
    const u2 = makeDone(2, 'verdanken', 'يدين بالفضل لـ');
    const u1 = makeDone(1, 'vor sich hinarbeiten', 'يعمل في صمت بمفرده');
    mockClips = mockClips.map(c => (c.id === 2 ? u2 : (c.id === 1 ? u1 : c)));
    return {
      ok: true, status: 200,
      json: async () => ({ items: [u2, u1], processed_count: 2, remaining_ids: [], rate_limited: false, retry_after_sec: 0, limit_type: '' })
    };
  }
  if (String(url) === '/api/translate/quick') {
    translateCalls.push(JSON.parse(opts.body || '{}'));
    return { ok: true, status: 200, json: async () => ({ text: 'vor sich hinarbeiten', arabic_meaning: 'يعمل في صمت بمفرده', context_meaning_ar: 'يعمل في صمت بمفرده' }) };
  }
  if (String(url) === '/api/clips') return { ok: true, status: 200, json: async () => ({ total: mockClips.length, special_total: 0, items: mockClips }) };
  if (String(url) === '/api/documents') return { ok: true, status: 200, json: async () => [] };
  if (String(url) === '/api/version') return { ok: true, status: 200, json: async () => ({ version: 'v49' }) };
  return { ok: true, status: 200, json: async () => ({}) };
};

const fastSetTimeout = (fn, ms) => setTimeout(fn, Math.min(Number(ms) || 0, 2));
const ctx = {
  window: fakeWindow, document: fakeDocument, localStorage, fetch: fakeFetch,
  Audio: class { play() { return Promise.resolve(); } pause() {} },
  CSS: { escape: s => String(s) }, Node: { ELEMENT_NODE: 1, TEXT_NODE: 3 },
  AbortController, setTimeout: fastSetTimeout, clearTimeout, setInterval, clearInterval,
  requestAnimationFrame: fn => setTimeout(fn, 0),
  console, Math, Date, JSON, Array, Object, String, Number, Boolean, RegExp, Set, Map, Promise, Error, encodeURIComponent, parseInt, parseFloat, isNaN,
};
ctx.globalThis = ctx;

(async () => {
  vm.runInNewContext(appScript, ctx);
  await new Promise(r => setTimeout(r, 40));

  const hooks = fakeWindow.__testHooks;
  assert(hooks && typeof hooks.isPoisonedLiteralAr === 'function', 'Test hooks must attach');
  // 1. Poisoned literal detector flags card #1 & popup lookup bypasses poisoned localStorage cache!
  assert.strictEqual(hooks.isPoisonedLiteralAr('vor sich hinarbeiten', 'العمل تجاه نفسك'), true);
  assert.strictEqual(hooks.clipNeedsMultiMeaningAudit(mockClips[0]), true);
  assert.strictEqual(idMap.get('clip-batch-audit-count').textContent, '4', 'Poisoned #1 must be included in audit count');
  await hooks.fetchMeaningForPopup('vor sich hinarbeiten', 'vor sich hinarbeiten');
  assert.strictEqual(translateCalls.length, 1, 'Popup lookup must call /api/translate/quick when cache is poisoned');
  assert(idMap.get('sel-word-ar').textContent.includes('يعمل في صمت بمفرده'));

  // 2. Bulk audit sends chunked /api/clips/enrich-rich-batch, pauses on TPM 429, auto-resumes [3, 4] & completes all 4!
  idMap.get('clip-batch-audit-btn').click();
  for (let w = 0; w < 120; w++) {
    await new Promise(r => setTimeout(r, 25));
    if (batchCalls.length >= 2 && idMap.get('clip-batch-stop-btn').classList.contains('hidden')) break;
  }
  assert.strictEqual(batchCalls.length, 2, 'Must make exactly 2 batch calls (initial 4 -> TPM 429 cooldown -> resume [3, 4])');
  assert(idMap.get('app-toast-message').textContent.includes('4'), 'Completion toast must reflect all 4 audited cards');
  assert(!idMap.get('clip-audit-report-strip').classList.contains('hidden'), 'Audit report strip must list healed changes');

  console.log('BATCH_RESUME_IDIOM_E2E_OK');
})().catch((err) => { console.error(err); process.exit(1); });
"""
    harness_path.write_text(harness_js, encoding="utf-8")
    res = subprocess.run(["node", str(harness_path), str(index_path)], capture_output=True, text=True)
    assert res.returncode == 0, f"Batch resume Node verification failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "BATCH_RESUME_IDIOM_E2E_OK" in res.stdout


def test_audio_trimmer_popover_zoom_splitscreen_positioning(tmp_path):
    """Runs node --check on audio_trimmer.html JS and verifies zoom-safe split-screen popover bounds."""
    from pathlib import Path
    import re
    import subprocess

    trimmer_path = Path(__file__).resolve().parents[1] / "app" / "static" / "audio_trimmer.html"
    html = trimmer_path.read_text(encoding="utf-8")
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    assert scripts, "Expected inline <script> in audio_trimmer.html"
    inline_js = scripts[-1]

    js_path = tmp_path / "audio_trimmer_inline.js"
    js_path.write_text(inline_js, encoding="utf-8")
    chk = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
    assert chk.returncode == 0, f"node --check failed on audio_trimmer.html JS:\n{chk.stderr}"

    # Verify CSS does not rely on unzoomed 100vw or omit overflow containment
    assert "width: 335px;" in html
    assert "max-height: calc(100% - 20px);" in html
    assert "overflow-y: auto;" in html
    assert "100vw" not in html

    harness_path = tmp_path / "audio_trimmer_popover_test.js"
    harness_js = r"""
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');

const html = fs.readFileSync(process.argv[2], 'utf8');
const scriptMatch = html.match(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/i);
assert(scriptMatch, 'Expected inline script');
const inlineSrc = scriptMatch[1];

// 1. Extract and exhaustively unit-test computeWordPopoverPosition directly from production HTML
const fnStart = inlineSrc.indexOf('function computeWordPopoverPosition(');
const fnEnd = inlineSrc.indexOf('function getLivePopoverAnchorRect(');
assert(fnStart >= 0 && fnEnd > fnStart, 'Could not locate computeWordPopoverPosition');
const fnSrc = inlineSrc.slice(fnStart, fnEnd);

const unitSandbox = { Math, Number, Object, Array };
vm.runInNewContext(`${fnSrc}\nthis.computeWordPopoverPosition = computeWordPopoverPosition;`, unitSandbox);
const computePos = unitSandbox.computeWordPopoverPosition;

function assertInsideViewport(res, vw, vh, label) {
  assert(res.visualRect.left >= 0, `${label}: visual left ${res.visualRect.left} < 0`);
  assert(res.visualRect.top >= 0, `${label}: visual top ${res.visualRect.top} < 0`);
  assert(res.visualRect.right <= vw + 0.01, `${label}: visual right ${res.visualRect.right} > vw ${vw}`);
  assert(res.visualRect.bottom <= vh + 0.01, `${label}: visual bottom ${res.visualRect.bottom} > vh ${vh}`);
  assert(res.visualRect.width > 0 && res.visualRect.height > 0, `${label}: empty dimensions`);
}

// Scenario A: 'ganzen' in middle of narrow split-screen (680x760) at 140% zoom, lower-mid line
const ganzenRes = computePos({
  anchorRect: { left: 290, top: 440, right: 360, bottom: 472, width: 70, height: 32 },
  popoverWidth: 335,
  popoverHeight: 255,
  viewportWidth: 680,
  viewportHeight: 760,
  zoomScale: 1.4,
  margin: 12,
  gap: 8,
});
assertInsideViewport(ganzenRes, 680, 760, 'ganzen@140%');
assert.strictEqual(ganzenRes.placement, 'above', 'ganzen lower-mid must flip cleanly above instead of dropping off bottom');
assert(ganzenRes.visualRect.bottom <= 440, `ganzen popover bottom ${ganzenRes.visualRect.bottom} must sit above word top 440`);

// Scenario B: 'ausgesuchten' near right edge of transcript in split-screen (680x760) at 140% zoom
const ausgeRes = computePos({
  anchorRect: { left: 545, top: 440, right: 655, bottom: 472, width: 110, height: 32 },
  popoverWidth: 335,
  popoverHeight: 265,
  viewportWidth: 680,
  viewportHeight: 760,
  zoomScale: 1.4,
  margin: 12,
  gap: 8,
});
assertInsideViewport(ausgeRes, 680, 760, 'ausgesuchten@140%');
assert(ausgeRes.visualRect.right <= 680 - 12 * 1.4 + 0.5, 'ausgesuchten must stay strictly inside right padding');

// Scenario C: Narrower split-screen (480x700) at 150% zoom -> responsive width shrinks below 335px local
const ultraNarrow = computePos({
  anchorRect: { left: 380, top: 200, right: 460, bottom: 228, width: 80, height: 28 },
  popoverWidth: 335,
  popoverHeight: 240,
  viewportWidth: 480,
  viewportHeight: 700,
  zoomScale: 1.5,
  margin: 12,
  gap: 8,
});
assertInsideViewport(ultraNarrow, 480, 700, 'ultraNarrow@150%');
assert(ultraNarrow.width <= Math.floor(480 / 1.5 - 24), 'Must cap width to fit 150% zoomed narrow viewport');

// Scenario D: Short wide split-screen (960x380) at 140% zoom where neither above nor below fits -> side placement!
const shortWide = computePos({
  anchorRect: { left: 740, top: 150, right: 860, bottom: 185, width: 120, height: 35 },
  popoverWidth: 335,
  popoverHeight: 220,
  viewportWidth: 960,
  viewportHeight: 380,
  zoomScale: 1.4,
  margin: 12,
  gap: 8,
});
assertInsideViewport(shortWide, 960, 380, 'shortWide@140%');
assert.strictEqual(shortWide.placement, 'left', 'Must place beside word on left when neither above nor below fits');
assert(shortWide.visualRect.right < 740, 'Side popover must not cover the word');

// Scenario E: Exhaustive grid sweep across zooms [0.7..1.5], split-screen sizes, and word coordinates
for (const zoomScale of [0.7, 1.0, 1.25, 1.4, 1.5]) {
  for (const [vw, vh] of [[420, 420], [520, 680], [680, 760], [768, 820], [1280, 720]]) {
    for (const [rx, ry] of [[8, 12], [vw * 0.45, vh * 0.52], [vw - 95, vh * 0.55], [vw - 110, vh - 40]]) {
      const res = computePos({
        anchorRect: { left: rx, top: ry, right: rx + 85, bottom: ry + 28, width: 85, height: 28 },
        popoverWidth: 335,
        popoverHeight: 265,
        viewportWidth: vw,
        viewportHeight: vh,
        zoomScale,
        margin: 12,
        gap: 8,
      });
      assertInsideViewport(res, vw, vh, `grid z=${zoomScale} ${vw}x${vh} (${rx},${ry})`);
    }
  }
}

// 2. Full DOM Integration Harness running the entire audio_trimmer.html inline script
class ClassList {
  constructor(el) { this.el = el; this.set = new Set(); }
  _sync() { this.el._className = Array.from(this.set).join(' '); }
  add(...names) { names.forEach(n => n && this.set.add(n)); this._sync(); }
  remove(...names) { names.forEach(n => this.set.delete(n)); this._sync(); }
  toggle(n, force) {
    const on = force === undefined ? !this.set.has(n) : Boolean(force);
    if (on) this.set.add(n); else this.set.delete(n);
    this._sync();
    return on;
  }
  contains(n) { return this.set.has(n); }
}

class MockEl {
  constructor(tag, id = '') {
    this.tagName = String(tag || 'div').toUpperCase();
    this.id = id;
    this.nodeType = 1;
    this.style = {};
    this.dataset = {};
    this.attributes = {};
    this._html = '';
    this.textContent = '';
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.children = [];
    this.parentElement = null;
    this.listeners = {};
    this.classList = new ClassList(this);
    this._rect = { left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 };
    this._offsetW = 0;
    this._offsetH = 0;
    this.isConnected = true;
  }
  setAttribute(k, v) {
    this.attributes[k] = String(v);
    if (k === 'class') {
      this.classList.set = new Set(String(v).split(/\s+/).filter(Boolean));
    }
  }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attributes, k) ? this.attributes[k] : null; }
  addEventListener(type, fn) {
    if (!this.listeners[type]) this.listeners[type] = [];
    this.listeners[type].push(fn);
  }
  removeEventListener(type, fn) {
    if (!this.listeners[type]) return;
    this.listeners[type] = this.listeners[type].filter(f => f !== fn);
  }
  dispatchEvent(evt) {
    evt.target = evt.target || this;
    evt.preventDefault = evt.preventDefault || (() => {});
    evt.stopPropagation = evt.stopPropagation || (() => {});
    const list = this.listeners[evt.type] || [];
    for (const fn of list) fn(evt);
  }
  closest(sel) {
    let cur = this;
    while (cur) {
      if (cur._matches(sel)) return cur;
      cur = cur.parentElement;
    }
    return null;
  }
  _matches(sel) {
    if (sel.startsWith('.')) return this.classList.contains(sel.slice(1));
    if (sel.startsWith('#')) return this.id === sel.slice(1);
    const m = sel.match(/^\[([^\]=]+)(?:="([^"]*)")?\]$/);
    if (m) {
      const val = this.getAttribute(m[1]);
      return m[2] === undefined ? val !== null : val === m[2];
    }
    return this.tagName.toLowerCase() === sel.toLowerCase();
  }
  contains(other) {
    let cur = other;
    while (cur) { if (cur === this) return true; cur = cur.parentElement; }
    return false;
  }
  getBoundingClientRect() { return { ...this._rect }; }
  get offsetWidth() {
    if (this.id === 'word-popover') {
      const wPx = parseInt(this.style.width || '335', 10) || 335;
      const maxW = parseInt(this.style.maxWidth || '9999', 10) || 9999;
      return Math.min(wPx, maxW);
    }
    return this._offsetW;
  }
  get offsetHeight() {
    if (this.id === 'word-popover') {
      const contentH = this._html.includes('معاني أخرى:') ? 295 : 210;
      const maxH = parseInt(this.style.maxHeight || '9999', 10) || 9999;
      return Math.min(contentH, maxH);
    }
    return this._offsetH;
  }
  set innerHTML(val) {
    this._html = String(val || '');
  }
  get innerHTML() { return this._html; }
  querySelectorAll() { return []; }
  querySelector() { return null; }
  appendChild(ch) { ch.parentElement = this; this.children.push(ch); return ch; }
  remove() {}
  focus() {}
  click() {}
}

const idEls = new Map();
for (const tagId of [
  'word-popover', 'src-tab-upload', 'src-tab-youtube', 'src-tab-playlist',
  'panel-upload', 'panel-youtube', 'panel-playlist', 'file-input', 'dropzone',
  'selected-file-pill', 'youtube-url-input', 'playlist-url-input', 'btn-preview-playlist',
  'playlist-preview-wrap', 'playlist-preview-title', 'playlist-preview-count',
  'playlist-preview-list', 'pl-sel-new', 'pl-sel-all', 'pl-sel-none',
  'pl-chk-transcribe', 'pl-chk-vocab', 'pl-chk-vocab-lbl', 'pl-chk-delete-raw',
  'btn-start-playlist-job', 'playlist-job-banner', 'pending-resume-banner',
  'pending-resume-text', 'btn-resume-pending', 'custom-title-input',
  'btn-process-audio', 'btn-process-label', 'items-list', 'empty-state',
  'items-count-badge', 'toast', 'at-b2-modal', 'at-b2-close', 'at-b2-doc-title',
  'at-b2-reextract', 'at-b2-summary', 'at-b2-lvl-pills', 'at-b2-sort-toggle',
  'at-b2-saved-banner', 'at-b2-list', 'at-b2-sel-new', 'at-b2-sel-all',
  'at-b2-sel-none', 'at-b2-enrich-cb', 'at-b2-save-doc', 'at-b2-sel-count',
  'at-b2-export-csv', 'at-b2-export-txt',
  'range-min-silence', 'num-min-silence', 'lbl-min-silence',
  'range-keep-silence', 'num-keep-silence', 'lbl-keep-silence',
  'range-noise-db', 'num-noise-db', 'lbl-noise-db'
]) {
  idEls.set(tagId, new MockEl('div', tagId));
}
idEls.get('word-popover').classList.add('word-popover', 'hidden');

// Live transcript word spans for 'ganzen' and 'ausgesuchten' + transcript-box container
const boxEl = new MockEl('div');
boxEl.setAttribute('data-transcript-box', '1');
boxEl._rect = { left: 20, top: 200, right: 660, bottom: 520, width: 640, height: 320 };

const spanGanzen = new MockEl('span');
spanGanzen.classList.add('tw-word');
spanGanzen.setAttribute('data-card-id', '1');
spanGanzen.setAttribute('data-word-idx', '0');
spanGanzen.setAttribute('data-seg', '0');
spanGanzen.textContent = 'ganzen';
spanGanzen._rect = { left: 280, top: 440, right: 350, bottom: 470, width: 70, height: 30 };
boxEl.appendChild(spanGanzen);

const spanAusge = new MockEl('span');
spanAusge.classList.add('tw-word');
spanAusge.setAttribute('data-card-id', '1');
spanAusge.setAttribute('data-word-idx', '1');
spanAusge.setAttribute('data-seg', '0');
spanAusge.textContent = 'ausgesuchten';
spanAusge._rect = { left: 550, top: 440, right: 655, bottom: 470, width: 105, height: 30 };
boxEl.appendChild(spanAusge);

const itemsListEl = idEls.get('items-list');
itemsListEl.querySelector = (sel) => {
  if (sel === '.tw-word[data-card-id="1"][data-word-idx="0"]') return spanGanzen;
  if (sel === '.tw-word[data-card-id="1"][data-word-idx="1"]') return spanAusge;
  if (sel === 'audio[data-player-id="1"]') return null;
  return null;
};
itemsListEl.querySelectorAll = () => [];

const docListeners = {};
const winListeners = {};
const documentMock = {
  documentElement: { style: { zoom: '1' }, clientWidth: 680, clientHeight: 740 },
  body: new MockEl('body'),
  getElementById: (id) => idEls.get(id) || null,
  querySelectorAll: () => [],
  querySelector: () => null,
  createElement: (tag) => new MockEl(tag),
  addEventListener: (t, fn) => { (docListeners[t] = docListeners[t] || []).push(fn); },
};

const windowMock = {
  innerWidth: 680,
  innerHeight: 740,
  location: { origin: 'http://127.0.0.1:8095' },
  parent: null,
  addEventListener: (t, fn) => { (winListeners[t] = winListeners[t] || []).push(fn); },
  getSelection: () => null,
  confirm: () => true,
};

let translateCalls = 0;
async function mockFetch(url) {
  const u = String(url);
  if (u === '/api/clips' || u === '/coach/api/clips') {
    return { ok: true, status: 200, json: async () => ({ items: [] }) };
  }
  if (u === '/api/audio-trimmer/items') {
    return {
      ok: true,
      status: 200,
      json: async () => ({
        items: [{ id: 1, title: 'Goethe B2', source_type: 'upload', original_duration_sec: 120, trimmed_duration_sec: 100, saved_duration_sec: 20, removed_pauses_count: 4, min_silence_sec: 2.0, keep_silence_sec: 0.7, noise_db: -35, has_transcript: true }]
      })
    };
  }
  if (u === '/api/audio-trimmer/items/1/transcript') {
    return {
      ok: true,
      status: 200,
      json: async () => ({
        has_transcript: true,
        full_text: 'ganzen ausgesuchten',
        segments: [{ start: 0, end: 4, text: 'ganzen ausgesuchten' }],
        words: [
          { word: 'ganzen', start: 0.2, end: 0.9, seg_idx: 0 },
          { word: 'ausgesuchten', start: 1.0, end: 1.9, seg_idx: 0 },
        ]
      })
    };
  }
  if (u === '/api/audio-trimmer/items/1/vocab') {
    return { ok: true, status: 200, json: async () => ({ has_vocab: false }) };
  }
  if (u === '/api/audio-trimmer/playlist-jobs/active') {
    return { ok: true, status: 200, json: async () => ({ has_active: false }) };
  }
  if (u === '/api/translate/quick') {
    translateCalls += 1;
    return {
      ok: true,
      status: 200,
      json: async () => ({
        context_meaning_ar: 'مختارة بعناية',
        other_meanings_ar: 'منتقاة، مختارة، مصطفاة، متميزة (معاني متعددة تزيد ارتفاع البطاقة)',
        is_contextual: true,
      })
    };
  }
  return { ok: true, status: 200, json: async () => ({}) };
}

const storageMap = new Map([['videos1_zoom_pct_v1', '140']]);
const rafQueue = [];
const sandbox = {
  window: windowMock,
  document: documentMock,
  localStorage: {
    getItem: (k) => storageMap.has(k) ? storageMap.get(k) : null,
    setItem: (k, v) => storageMap.set(k, String(v)),
  },
  fetch: mockFetch,
  Audio: class { pause() {} play() { return Promise.resolve(); } },
  setTimeout,
  clearTimeout,
  requestAnimationFrame: (cb) => { rafQueue.push(cb); return rafQueue.length; },
  cancelAnimationFrame: () => {},
  URL: { createObjectURL: () => 'blob:1', revokeObjectURL: () => {} },
  FormData: class { append() {} },
  Date,
  Math,
  Number,
  String,
  Boolean,
  Array,
  Object,
  Map,
  Set,
  JSON,
  Promise,
  Error,
  encodeURIComponent,
  parseInt,
  parseFloat,
  console,
};
sandbox.window.document = documentMock;
sandbox.window.localStorage = sandbox.localStorage;

vm.runInNewContext(inlineSrc, sandbox);

(async () => {
  // Wait for preloadTranscriptForItem & loadItems async ticks
  for (let i = 0; i < 20; i++) await new Promise(r => setTimeout(r, 10));

  assert.strictEqual(documentMock.documentElement.style.zoom, '1.4', 'Must restore 140% zoom on init');
  const pop = idEls.get('word-popover');

  function readPopVisualBox(z) {
    const left = parseFloat(pop.style.left);
    const top = parseFloat(pop.style.top);
    const w = pop.offsetWidth;
    const h = pop.offsetHeight;
    return {
      left: left * z,
      top: top * z,
      right: (left + w) * z,
      bottom: (top + h) * z,
      placement: pop.dataset.placement,
    };
  }

  // Click 'ganzen' in split-screen (680x740) at 140% zoom
  // Check initial loading placement ('above' since 210px fits above 440px but not below 470px)
  itemsListEl.dispatchEvent({ type: 'click', target: spanGanzen });
  const boxGanzenLoading = readPopVisualBox(1.4);
  assert.strictEqual(boxGanzenLoading.placement, 'above', 'Loading popover must immediately flip above word');
  for (let i = 0; i < 10; i++) await new Promise(r => setTimeout(r, 10));
  assert(translateCalls >= 1, 'Expected contextual translation fetch on word click');
  assert(!pop.classList.contains('hidden'), 'Popover must be visible after click');

  const boxGanzen = readPopVisualBox(1.4);
  assert(boxGanzen.left >= 0 && boxGanzen.right <= 680, `ganzen DOM visual X out of bounds: ${JSON.stringify(boxGanzen)}`);
  assert(boxGanzen.top >= 0 && boxGanzen.bottom <= 740, `ganzen DOM visual Y out of bounds: ${JSON.stringify(boxGanzen)}`);
  assert(['above', 'clamped-above'].includes(boxGanzen.placement), `Expanded 295px-tall popover at 140% zoom must stay above word, got ${boxGanzen.placement}`);
  assert(boxGanzen.bottom <= 440, `ganzen popover bottom ${boxGanzen.bottom} must not drop below word top 440`);

  // Click 'ausgesuchten' near right edge in split-screen (680x740) at 140% zoom
  itemsListEl.dispatchEvent({ type: 'click', target: spanAusge });
  for (let i = 0; i < 10; i++) await new Promise(r => setTimeout(r, 10));
  const boxAusge = readPopVisualBox(1.4);
  assert(boxAusge.left >= 0 && boxAusge.right <= 680 - 12 * 1.4 + 1, `ausgesuchten DOM visual X clipped right edge: ${JSON.stringify(boxAusge)}`);
  assert(boxAusge.top >= 0 && boxAusge.bottom <= 740 - 12 * 1.4 + 1, `ausgesuchten DOM visual Y clipped bottom: ${JSON.stringify(boxAusge)}`);

  // Simulate split-screen resize narrower (460x620) & verify resize listener keeps popover inside viewport
  windowMock.innerWidth = 460;
  windowMock.innerHeight = 620;
  (winListeners.resize || []).forEach(fn => fn({ type: 'resize' }));
  while (rafQueue.length) rafQueue.shift()();
  const boxResized = readPopVisualBox(1.4);
  assert(boxResized.left >= 0 && boxResized.right <= 460, `Resized visual X out of bounds: ${JSON.stringify(boxResized)}`);
  assert(boxResized.top >= 0 && boxResized.bottom <= 620, `Resized visual Y out of bounds: ${JSON.stringify(boxResized)}`);

  // Simulate transcript scroll moving word up, and verify scroll listener repositions popover
  spanAusge._rect = { left: 340, top: 240, right: 430, bottom: 268, width: 90, height: 28 };
  itemsListEl.dispatchEvent({ type: 'scroll', target: boxEl });
  while (rafQueue.length) rafQueue.shift()();
  const boxScrolled = readPopVisualBox(1.4);
  assert(boxScrolled.top >= 0 && boxScrolled.bottom <= 620, `Scrolled visual Y out of bounds: ${JSON.stringify(boxScrolled)}`);

  console.log('AUDIO_TRIMMER_POPOVER_ZOOM_SPLITSCREEN_OK');
})().catch((err) => { console.error(err); process.exit(1); });
"""
    harness_path.write_text(harness_js, encoding="utf-8")
    res = subprocess.run(["node", str(harness_path), str(trimmer_path)], capture_output=True, text=True)
    assert res.returncode == 0, f"Audio trimmer popover Node test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "AUDIO_TRIMMER_POPOVER_ZOOM_SPLITSCREEN_OK" in res.stdout


def test_sentence_memorizer_highlights_crud_merge_and_persistence(client, monkeypatch):
    """Tests saving, loading, updating, overlapping, merge-remapping, and deleting persistent highlights on memory sentences."""
    from app.services import sentence_memorizer as sm

    sample = "Es gibt verschiedene Möglichkeiten.\nMan kann sie täglich nutzen."

    def fake_groq(prompt, system_prompt):
        if '"full_translation_ar"' in system_prompt:
            return {
                "full_translation_ar": "توجد إمكانيات مختلفة. يمكن للمرء استخدامها يومياً.",
                "chunk_translations": [
                    {"idx": 0, "ar": "توجد إمكانيات مختلفة."},
                    {"idx": 1, "ar": "يمكن للمرء استخدامها يومياً."},
                ],
                "glossary": [
                    {"word_de": "Möglichkeiten", "lemma_de": "die Möglichkeit", "meaning_ar": "إمكانيات"},
                ],
            }
        return {
            "chunk_translations": [
                {"idx": 0, "ar": "توجد إمكانيات مختلفة. يمكن للمرء استخدامها يومياً."},
            ]
        }

    monkeypatch.setattr(sm, "_call_groq_json", fake_groq)

    sid = None
    try:
        r_create = client.post(
            "/api/memory-sentences",
            json={"text_de": sample, "split_mode": "manual", "tag": "قواعد"},
        )
        assert r_create.status_code == 200
        created = r_create.json()
        sid = created["id"]
        assert created["highlights"] == []
        full_de = created["text_de"]
        chunk0 = created["chunks"][0]["de"]
        chunk1 = created["chunks"][1]["de"]

        # 1. Create full-text highlight on "verschiedene Möglichkeiten"
        s_phrase = full_de.index("verschiedene Möglichkeiten")
        e_phrase = s_phrase + len("verschiedene Möglichkeiten")
        r_hl1 = client.post(
            f"/api/memory-sentences/{sid}/highlights",
            json={
                "target_scope": "full",
                "chunk_index": -1,
                "start_offset": s_phrase,
                "end_offset": e_phrase,
                "selected_text": "verschiedene Möglichkeiten",
                "color": "yellow",
            },
        )
        assert r_hl1.status_code == 200
        hl1 = r_hl1.json()["highlight"]
        assert hl1["selected_text"] == "verschiedene Möglichkeiten"
        assert hl1["color"] == "yellow"

        # 2. Create chunk highlights on chunk 0 and chunk 1
        s_c0 = chunk0.index("Möglichkeiten")
        r_hl2 = client.post(
            f"/api/memory-sentences/{sid}/highlights",
            json={
                "target_scope": "chunk",
                "chunk_index": 0,
                "start_offset": s_c0,
                "end_offset": s_c0 + len("Möglichkeiten"),
                "selected_text": "Möglichkeiten",
                "color": "pink",
            },
        )
        assert r_hl2.status_code == 200
        hl2 = r_hl2.json()["highlight"]

        s_c1 = chunk1.index("täglich")
        r_hl3 = client.post(
            f"/api/memory-sentences/{sid}/highlights",
            json={
                "target_scope": "chunk",
                "chunk_index": 1,
                "start_offset": s_c1,
                "end_offset": s_c1 + len("täglich"),
                "selected_text": "täglich",
                "color": "green",
            },
        )
        assert r_hl3.status_code == 200

        # 3. Simulate reload via GET /api/memory-sentences: text_de & chunks untouched, highlights persisted
        r_reload = client.get("/api/memory-sentences")
        assert r_reload.status_code == 200
        reloaded = next(it for it in r_reload.json()["items"] if it["id"] == sid)
        assert reloaded["text_de"] == full_de
        assert len(reloaded["highlights"]) == 3

        # 4. Update highlight color via PATCH
        r_patch = client.patch(
            f"/api/memory-sentences/highlights/{hl2['id']}",
            json={"color": "blue"},
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["highlight"]["color"] == "blue"

        # Validation checks (bad color / bad offsets / missing highlight)
        assert client.patch(
            f"/api/memory-sentences/highlights/{hl2['id']}",
            json={"color": "not-a-color"},
        ).status_code == 400
        assert client.post(
            f"/api/memory-sentences/{sid}/highlights",
            json={"target_scope": "full", "chunk_index": -1, "start_offset": 2, "end_offset": 9999, "color": "yellow"},
        ).status_code == 400
        assert client.delete("/api/memory-sentences/highlights/999999").status_code == 404

        # 5. Overlapping highlight splits cleanly without corrupting sentence text
        s_ov = full_de.index("gibt verschiedene")
        e_ov = s_ov + len("gibt verschiedene")
        r_ov = client.post(
            f"/api/memory-sentences/{sid}/highlights",
            json={
                "target_scope": "full",
                "chunk_index": -1,
                "start_offset": s_ov,
                "end_offset": e_ov,
                "color": "orange",
            },
        )
        assert r_ov.status_code == 200
        full_hls = [h for h in r_ov.json()["highlights"] if h["target_scope"] == "full"]
        assert [(h["selected_text"], h["color"]) for h in full_hls] == [
            ("gibt verschiedene", "orange"),
            ("Möglichkeiten", "yellow"),
        ]

        # 6. Merge chunks (simulating `دمج`): chunk highlights remap cleanly onto merged chunk
        merged_raw = f"{chunk0} {chunk1}"
        r_merge = client.put(
            f"/api/memory-sentences/{sid}/edit",
            json={"raw_text_de": merged_raw},
        )
        assert r_merge.status_code == 200
        merged = r_merge.json()
        assert merged["resplit_only"] is True
        assert merged["text_de"] == full_de
        assert len(merged["chunks"]) == 1
        merged_chunk_text = merged["chunks"][0]["de"]
        chunk_hls = [h for h in merged["highlights"] if h["target_scope"] == "chunk"]
        assert len(chunk_hls) == 2
        for h in chunk_hls:
            assert h["chunk_index"] == 0
            assert merged_chunk_text[h["start_offset"]:h["end_offset"]] == h["selected_text"]
        assert {(h["selected_text"], h["color"]) for h in chunk_hls} == {
            ("Möglichkeiten", "blue"),
            ("täglich", "green"),
        }

        # 7. Delete one highlight and confirm remaining stay intact
        del_target_id = chunk_hls[0]["id"]
        r_del_hl = client.delete(f"/api/memory-sentences/highlights/{del_target_id}")
        assert r_del_hl.status_code == 200
        assert r_del_hl.json()["deleted"] is True
        assert len(r_del_hl.json()["highlights"]) == 3

        # 8. Delete sentence cascades cleanly
        assert client.delete(f"/api/memory-sentences/{sid}").status_code == 200
        assert client.get(f"/api/memory-sentences/{sid}/highlights").status_code == 404
        sid = None
    finally:
        if sid is not None:
            client.delete(f"/api/memory-sentences/{sid}")


def test_sentences_page_popover_lookup_clips_and_viewport_clamping_js(client, tmp_path):
    """Validates sentences.html JS syntax, tokenization, highlight rendering, lookup/clips handoff, and viewport clamping."""
    import subprocess
    from pathlib import Path

    page_res = client.get("/sentences/")
    assert page_res.status_code == 200
    assert "no-store" in page_res.headers.get("cache-control", "")
    html = page_res.text
    for tok in (
        "btn-hl-toolkit",
        "hl-palette-popover",
        "sv-word-popover",
        "computeWordPopoverPosition",
        "/api/translate/quick",
        "/api/reader/translate-passage",
        "/api/clips",
        "de_coach_clips_updated",
        "german_clips_updated",
        "/api/tts",
    ):
        assert tok in html

    sentences_path = Path(__file__).resolve().parent.parent / "app" / "static" / "sentences.html"
    harness_path = tmp_path / "sentences_popover_test.js"
    harness_js = r"""
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');

const html = fs.readFileSync(process.argv[2], 'utf8');
const scriptMatch = html.match(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/i);
assert(scriptMatch, 'Expected inline script in sentences.html');
const inlineSrc = scriptMatch[1];

// 1. Validate full inline script compiles cleanly
new vm.Script(inlineSrc, { filename: 'sentences.inline.js' });

// 2. Unit-test computeWordPopoverPosition, tokenizeGermanText, snapRangeToWordBoundaries, and highlight segmentation
const fnPosStart = inlineSrc.indexOf('function computeWordPopoverPosition(');
const fnPosEnd = inlineSrc.indexOf('function getLivePopoverAnchorRect(');
assert(fnPosStart >= 0 && fnPosEnd > fnPosStart, 'Could not locate computeWordPopoverPosition');
const fnTokStart = inlineSrc.indexOf('function escapeHTML(');
const fnTokEnd = inlineSrc.indexOf('function getSentenceSourceText(');
assert(fnTokStart >= 0 && fnTokEnd > fnTokStart, 'Could not locate tokenizer helpers');

const unitSandbox = {
  Math, Number, Object, Array, String, Boolean, Map, Set, RegExp,
  GERMAN_LETTER_RE: /[A-Za-zÄÖÜäöüß]/,
  WORD_TOKEN_RE: /[A-Za-zÄÖÜäöüß0-9]+(?:[-'’][A-Za-zÄÖÜäöüß0-9]+)*/g,
  READER_COLORS: [{ key: 'yellow', hex: '#fde047', hlBg: 'rgba(254, 240, 138, 0.72)', border: '#eab308', label: 'أصفر' }],
  READER_COLOR_MAP: new Map([['yellow', { key: 'yellow', hex: '#fde047', hlBg: 'rgba(254, 240, 138, 0.72)', border: '#eab308', label: 'أصفر' }]]),
  lookupCache: new Map(),
  popoverState: null,
  localStorage: { getItem: () => null, setItem: () => {} },
  WORD_TR_CACHE_KEY: 'test_cache',
};
vm.runInNewContext(
  `${inlineSrc.slice(fnTokStart, fnTokEnd)}\n${inlineSrc.slice(fnPosStart, fnPosEnd)}\n` +
  `this.computeWordPopoverPosition = computeWordPopoverPosition;\n` +
  `this.tokenizeGermanText = tokenizeGermanText;\n` +
  `this.snapRangeToWordBoundaries = snapRangeToWordBoundaries;\n` +
  `this.renderInteractiveGermanHTML = renderInteractiveGermanHTML;`,
  unitSandbox
);

const sample = 'Es gibt verschiedene Möglichkeiten.';
const toks = unitSandbox.tokenizeGermanText(sample);
assert.strictEqual(toks.map(t => t.text).join(''), sample, 'Tokenization must preserve text 1:1');
assert.deepEqual(Array.from(toks.filter(t => t.isWord).map(t => t.text)), ['Es', 'gibt', 'verschiedene', 'Möglichkeiten']);

const snapped = unitSandbox.snapRangeToWordBoundaries(sample, 10, 26);
assert.strictEqual(snapped.text, 'verschiedene Möglichkeiten');
assert.strictEqual(snapped.startOffset, sample.indexOf('verschiedene'));
assert.strictEqual(snapped.endOffset, sample.indexOf('Möglichkeiten') + 'Möglichkeiten'.length);
assert.strictEqual(snapped.isSingleWord, false);

const hlHtml = unitSandbox.renderInteractiveGermanHTML(sample, 1, 'full', -1, [
  { id: 7, target_scope: 'full', chunk_index: -1, start_offset: snapped.startOffset, end_offset: snapped.endOffset, color: 'yellow' }
], sample);
assert(hlHtml.includes('<mark class="sv-hl" data-hl-id="7"'), 'Must wrap highlighted phrase in mark.sv-hl');
assert(hlHtml.includes('data-start="8"') && hlHtml.includes('data-start="21"'), 'Must preserve clickable sv-word spans inside highlighted mark');
const stripped = hlHtml.replace(/<[^>]+>/g, '');
assert.strictEqual(stripped, sample, 'Rendered interactive HTML must preserve exact German text');

// Viewport clamping at 100%, 140%, 150% zoom and split-screen sizes
for (const zoomScale of [1.0, 1.25, 1.4, 1.5]) {
  for (const [vw, vh] of [[480, 700], [680, 760], [960, 380], [1280, 720]]) {
    for (const [rx, ry] of [[8, 12], [vw * 0.45, vh * 0.55], [vw - 100, vh - 40]]) {
      const res = unitSandbox.computeWordPopoverPosition({
        anchorRect: { left: rx, top: ry, right: rx + 85, bottom: ry + 28, width: 85, height: 28 },
        popoverWidth: 335,
        popoverHeight: 255,
        viewportWidth: vw,
        viewportHeight: vh,
        zoomScale,
        margin: 12,
        gap: 8,
      });
      assert(res.visualRect.left >= 0 && res.visualRect.right <= vw + 0.01, `X out of bounds at z=${zoomScale}`);
      assert(res.visualRect.top >= 0 && res.visualRect.bottom <= vh + 0.01, `Y out of bounds at z=${zoomScale}`);
    }
  }
}

// 3. Full DOM integration harness running sentences.html inline script
class ClassList {
  constructor(el) { this.el = el; this.set = new Set(); }
  add(...names) { names.forEach(n => n && this.set.add(n)); }
  remove(...names) { names.forEach(n => this.set.delete(n)); }
  toggle(n, force) {
    const on = force === undefined ? !this.set.has(n) : Boolean(force);
    if (on) this.set.add(n); else this.set.delete(n);
    return on;
  }
  contains(n) { return this.set.has(n); }
}

class MockEl {
  constructor(tag, id = '') {
    this.tagName = String(tag || 'div').toUpperCase();
    this.id = id;
    this.nodeType = 1;
    this.style = {};
    this.dataset = {};
    this.attributes = {};
    this._html = '';
    this.textContent = '';
    this.value = '';
    this.listeners = {};
    this.classList = new ClassList(this);
    this._rect = { left: 260, top: 420, right: 370, bottom: 448, width: 110, height: 28 };
    this.offsetWidth = 335;
    this.offsetHeight = 230;
  }
  set innerHTML(v) { this._html = String(v || ''); }
  get innerHTML() { return this._html; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attributes, k) ? this.attributes[k] : null; }
  addEventListener(type, fn) {
    if (!this.listeners[type]) this.listeners[type] = [];
    this.listeners[type].push(fn);
  }
  dispatchEvent(evt) {
    evt.target = evt.target || this;
    evt.preventDefault = evt.preventDefault || (() => {});
    evt.stopPropagation = evt.stopPropagation || (() => {});
    for (const fn of (this.listeners[evt.type] || [])) fn(evt);
  }
  closest(sel) {
    let cur = this;
    while (cur) {
      if (sel.startsWith('.') && cur.classList && cur.classList.contains(sel.slice(1))) return cur;
      if (sel.startsWith('[') && sel.endsWith(']') && cur.getAttribute && cur.getAttribute(sel.slice(1, -1)) !== null) return cur;
      cur = cur.parentElement;
    }
    return null;
  }
  contains(other) {
    let cur = other;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentElement;
    }
    return false;
  }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  getBoundingClientRect() { return this._rect; }
}

const idEls = new Map();
const getEl = (id) => {
  if (!idEls.has(id)) idEls.set(id, new MockEl('div', id));
  return idEls.get(id);
};
const listEl = getEl('sentences-list');
const popEl = getEl('sv-word-popover');
popEl.classList.add('hidden');
const hlPalEl = getEl('hl-palette-popover');
hlPalEl.classList.add('hidden');

const store = { videos1_zoom_pct_v1: '140' };
const parentMessages = [];
const apiCalls = [];

const sandbox = {
  document: {
    documentElement: { style: {} },
    body: new MockEl('body'),
    getElementById: getEl,
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener: () => {},
    createElement: (t) => new MockEl(t),
  },
  window: {
    innerWidth: 680,
    innerHeight: 740,
    addEventListener: () => {},
    getSelection: () => null,
    parent: { postMessage: (msg) => parentMessages.push(msg) },
    location: { origin: 'http://127.0.0.1:8095' },
    speechSynthesis: { cancel: () => {} },
  },
  localStorage: {
    getItem: (k) => (Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null),
    setItem: (k, v) => { store[k] = String(v); },
  },
  fetch: async (url, opts = {}) => {
    const u = String(url);
    apiCalls.push({ url: u, method: opts.method || 'GET', body: opts.body ? JSON.parse(opts.body) : null });
    if (u === '/api/memory-sentences') {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          items: [{
            id: 42,
            text_de: 'Es gibt verschiedene Möglichkeiten.',
            full_translation_ar: 'توجد إمكانيات مختلفة.',
            chunks: [{ de: 'Es gibt verschiedene Möglichkeiten.', ar: 'توجد إمكانيات مختلفة.' }],
            glossary: [],
            highlights: [],
          }],
        }),
      };
    }
    if (u === '/api/clips' && (opts.method || 'GET') === 'GET') {
      return { ok: true, status: 200, json: async () => ({ items: [] }) };
    }
    if (u === '/api/translate/quick') {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          meaning_in_context: 'إمكانيات',
          other_meanings: ['فرص', 'احتمالات'],
          display_lemma: 'die Möglichkeit',
          save_word: 'die Möglichkeit',
          provider: 'groq',
        }),
      };
    }
    if (u === '/api/clips' && opts.method === 'POST') {
      return { ok: true, status: 200, json: async () => ({ id: 99, text: 'die Möglichkeit', is_special: false }) };
    }
    if (u === '/api/memory-sentences/42/highlights' && opts.method === 'POST') {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          highlight: { id: 12, sentence_id: 42, target_scope: 'full', chunk_index: -1, start_offset: 21, end_offset: 34, selected_text: 'Möglichkeiten', color: 'green' },
          highlights: [{ id: 12, sentence_id: 42, target_scope: 'full', chunk_index: -1, start_offset: 21, end_offset: 34, selected_text: 'Möglichkeiten', color: 'green' }],
        }),
      };
    }
    return { ok: true, status: 200, json: async () => ({}) };
  },
  requestAnimationFrame: (cb) => { cb(); return 1; },
  NodeFilter: { SHOW_TEXT: 4 },
  setTimeout,
  clearTimeout,
  URLSearchParams,
  Math, Number, String, Boolean, Array, Object, Map, Set, JSON, Promise, Error, Date, RegExp,
  encodeURIComponent, parseInt, parseFloat, console,
};
sandbox.window.document = sandbox.document;
sandbox.window.localStorage = sandbox.localStorage;

vm.runInNewContext(inlineSrc, sandbox);

(async () => {
  for (let i = 0; i < 15; i++) await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(sandbox.document.documentElement.style.zoom, '1.4', 'Zoom must restore to 1.4');
  assert(listEl.innerHTML.includes('data-sv-word="1"'), 'Must render clickable sv-word spans');

  // Simulate clicking word "Möglichkeiten"
  const wordSpan = new MockEl('span');
  wordSpan.classList.add('sv-word');
  wordSpan.setAttribute('data-sv-word', '1');
  wordSpan.setAttribute('data-sid', '42');
  wordSpan.setAttribute('data-scope', 'full');
  wordSpan.setAttribute('data-chunk-idx', '-1');
  wordSpan.setAttribute('data-start', '21');
  wordSpan.setAttribute('data-end', '34');
  wordSpan._rect = { left: 260, top: 440, right: 370, bottom: 468, width: 110, height: 28 };
  listEl.dispatchEvent({ type: 'click', target: wordSpan });

  for (let i = 0; i < 10; i++) await new Promise(r => setTimeout(r, 10));
  assert(!popEl.classList.contains('hidden'), 'Word popover must open on click');
  assert(popEl.innerHTML.includes('إمكانيات'), 'Popover must render main Arabic meaning');
  assert(popEl.innerHTML.includes('فرص'), 'Popover must render other meanings');
  assert(popEl.innerHTML.includes('die Möglichkeit'), 'Popover must render lemma pill');
  const leftVal = parseFloat(popEl.style.left);
  const topVal = parseFloat(popEl.style.top);
  assert(leftVal * 1.4 >= 0 && (leftVal + 335) * 1.4 <= 680 + 1, 'Popover X must stay inside split-screen viewport');
  assert(topVal * 1.4 >= 0 && (topVal + 230) * 1.4 <= 740 + 1, 'Popover Y must stay inside split-screen viewport');

  // Simulate clicking 📋 حافظة in popover
  const clipBtn = new MockEl('button');
  clipBtn.setAttribute('data-wp-save-clip', '0');
  popEl.dispatchEvent({ type: 'click', target: clipBtn });
  for (let i = 0; i < 10; i++) await new Promise(r => setTimeout(r, 10));

  const postClip = apiCalls.find(c => c.url === '/api/clips' && c.method === 'POST');
  assert(postClip, 'Must POST to /api/clips');
  assert.strictEqual(postClip.body.text, 'die Möglichkeit');
  assert.strictEqual(postClip.body.arabic_meaning, 'إمكانيات');
  assert.strictEqual(postClip.body.context_sentence, 'Es gibt verschiedene Möglichkeiten.');
  assert(parentMessages.some(m => m && m.type === 'de_coach_clips_updated'), 'Must notify parent portal to refresh 📌 الحافظة count');
  assert(Boolean(store.german_clips_updated), 'Must update german_clips_updated localStorage timestamp');

  // Simulate clicking green highlighter dot in popover
  const hlDotBtn = new MockEl('button');
  hlDotBtn.setAttribute('data-wp-hl-color', 'green');
  popEl.dispatchEvent({ type: 'click', target: hlDotBtn });
  for (let i = 0; i < 10; i++) await new Promise(r => setTimeout(r, 10));

  const postHl = apiCalls.find(c => c.url === '/api/memory-sentences/42/highlights' && c.method === 'POST');
  assert(postHl, 'Must POST new highlight to SQLite backend');
  assert.strictEqual(postHl.body.color, 'green');
  assert(listEl.innerHTML.includes('<mark class="sv-hl" data-hl-id="12"'), 'Must render persistent green mark after save');

  // Simulate multi-word phrase drag selection ("verschiedene Möglichkeiten")
  const svDeBox = new MockEl('div');
  svDeBox.classList.add('sv-de-text');
  svDeBox.setAttribute('data-sv-sid', '42');
  svDeBox.setAttribute('data-sv-scope', 'full');
  svDeBox.setAttribute('data-sv-chunk-idx', '-1');
  svDeBox.parentElement = listEl;
  const textNode = { nodeType: 3, nodeValue: 'Es gibt verschiedene Möglichkeiten.', parentElement: svDeBox };
  sandbox.document.createTreeWalker = () => {
    let yielded = false;
    return { nextNode: () => { if (!yielded) { yielded = true; return textNode; } return null; } };
  };
  sandbox.window.getSelection = () => ({
    isCollapsed: false,
    rangeCount: 1,
    toString: () => 'verschiedene Möglichkeiten',
    getRangeAt: () => ({
      startContainer: textNode,
      startOffset: 8,
      endContainer: textNode,
      endOffset: 34,
      getBoundingClientRect: () => ({ left: 180, top: 430, right: 360, bottom: 458, width: 180, height: 28 }),
    }),
  });
  listEl.dispatchEvent({ type: 'mouseup', target: svDeBox });
  for (let i = 0; i < 15; i++) await new Promise(r => setTimeout(r, 10));
  assert(!popEl.classList.contains('hidden'), 'Phrase popover must open on multi-word drag selection');
  assert(popEl.innerHTML.includes('verschiedene Möglichkeiten'), 'Popover must show selected multi-word phrase');

  console.log('SENTENCES_POPOVER_AND_HIGHLIGHTER_OK');
})().catch((err) => { console.error(err); process.exit(1); });
"""
    harness_path.write_text(harness_js, encoding="utf-8")
    res = subprocess.run(["node", str(harness_path), str(sentences_path)], capture_output=True, text=True)
    assert res.returncode == 0, f"Sentences popover Node test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "SENTENCES_POPOVER_AND_HIGHLIGHTER_OK" in res.stdout















