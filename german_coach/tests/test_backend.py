import os
import sys
import unittest
from pathlib import Path

# Ensure isolated DB path for testing before importing app modules
os.environ["DB_PATH"] = "/tmp/test_german_coach.db"

# Ensure app is in path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from app.config import get_env_status
from app.main import app
from app.db import (
    bulk_import_clips,
    bulk_insert_turns,
    check_db_health,
    clear_ai_chat,
    clear_clips,
    clear_turns,
    delete_clip,
    delete_turn,
    get_ai_chat,
    get_cached_correction,
    get_cached_word,
    get_clip_by_id,
    get_clips,
    get_history,
    get_radar_stats,
    get_turns,
    init_db,
    normalize_cache_key,
    save_ai_chat,
    save_clip,
    save_correction,
    save_turn,
    set_cached_correction,
    set_cached_word,
    update_clip,
)
from app.gemini_service import (
    GeminiKeyMissingError,
    compute_word_diff,
    correct_sentence,
)
from app.telegram_backup import (
    TelegramConfigMissingError,
    create_safe_sqlite_backup,
)


class TestGermanCoachBackend(unittest.TestCase):
    def setUp(self):
        init_db()

    def test_db_health_and_init(self):
        self.assertTrue(check_db_health())

    def test_word_diff(self):
        orig = "Ich habe ein Buch gekauft."
        corr = "Ich hatte ein Buch gekauft."
        diff = compute_word_diff(orig, corr)
        self.assertTrue(any(d["type"] == "removed" and "habe" in d["text"] for d in diff))
        self.assertTrue(any(d["type"] == "added" and "hatte" in d["text"] for d in diff))

    def test_save_and_retrieve_correction(self):
        sample_errors = [
            {
                "category": "Kasus",
                "error_text": "dem Buch",
                "correction_text": "das Buch",
                "explanation": "Akkusativobjekt erforderlich.",
            },
            {
                "category": "Wortstellung",
                "error_text": "weil ich bin müde",
                "correction_text": "weil ich müde bin",
                "explanation": "Verb am Ende im Nebensatz.",
            },
        ]
        sample_arabic = [
            {"arabic": "الكتاب", "german": "das Buch", "context": "Objekt"}
        ]
        sample_examples = [
            "Ich lese das Buch jeden Tag.",
            "Er schenkt ihr ein interessantes Buch.",
        ]

        saved = save_correction(
            original_text="Ich kaufe dem الكتاب weil ich bin müde.",
            corrected_text="Ich kaufe das Buch, weil ich müde bin.",
            level="B2",
            explanation="Korrektur von Kasus und Wortstellung im Nebensatz.",
            arabic_translations=sample_arabic,
            diff_data=[{"type": "equal", "text": "Ich kaufe "}],
            contextual_examples=sample_examples,
            errors=sample_errors,
        )

        self.assertIsNotNone(saved["id"])
        self.assertEqual(saved["level"], "B2")

        # Test history
        history = get_history(limit=5)
        self.assertGreaterEqual(len(history), 1)
        latest = history[0]
        self.assertEqual(latest["id"], saved["id"])
        self.assertEqual(len(latest["errors"]), 2)
        self.assertEqual(latest["arabic_translations"][0]["arabic"], "الكتاب")

        # Test radar
        radar = get_radar_stats()
        self.assertGreaterEqual(radar["total_corrections"], 1)
        self.assertGreaterEqual(radar["total_errors"], 2)
        categories = {c["category"]: c["count"] for c in radar["categories"]}
        self.assertIn("Kasus", categories)
        self.assertIn("Wortstellung", categories)

    def test_safe_backup_creation(self):
        backup_file = create_safe_sqlite_backup()
        self.assertTrue(backup_file.exists())
        self.assertTrue(backup_file.name.endswith(".db.gz"))
        self.assertGreater(backup_file.stat().st_size, 0)
        # Clean up backup test file
        backup_file.unlink()

    def test_frontend_index_and_static(self):
        client = TestClient(app)
        response = client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers.get("content-type", ""))
        self.assertIn("German Coach", response.text)

        # Check static files
        js_resp = client.get("/static/app.js")
        self.assertEqual(js_resp.status_code, 200)

        css_resp = client.get("/static/styles.css")
        self.assertEqual(css_resp.status_code, 200)

    def test_correction_caching(self):
        key = normalize_cache_key("Ich habe ein Buch gekauft.", "B2")
        self.assertEqual(key, "B2:du:ich habe ein buch gekauft.")

        sample_data = {
            "corrected_text": "Ich habe ein Buch gekauft.",
            "arabic_meaning": "اشتريت كتاباً.",
            "is_correct": True,
            "summary_ar": "الجملة صحيحة تماماً.",
        }
        set_cached_correction(key, "B2", sample_data)

        cached = get_cached_correction(key)
        self.assertIsNotNone(cached)
        self.assertEqual(cached["corrected_text"], sample_data["corrected_text"])
        self.assertTrue(cached["is_correct"])

    def test_word_meanings_cache(self):
        word = "zufriedenstellend"
        sample_examples = [{"de": "Das ist zufriedenstellend.", "ar": "هذا مرضٍ."}]
        saved = set_cached_word(word, "zufriedenstellend", "مرضٍ / مقبول", sample_examples)
        self.assertEqual(saved["word"], word)

        retrieved = get_cached_word("ZUFRIEDENSTELLEND")
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved["arabic_meaning"], "مرضٍ / مقبول")
        self.assertEqual(len(retrieved["examples"]), 1)

    def test_turns_crud_and_bulk(self):
        clear_turns()
        turn1 = save_turn(
            user_sentence="Ich gehe Schule.",
            corrected_german="Ich gehe zur Schule.",
            arabic_meaning="أنا ذاهب إلى المدرسة.",
            is_correct=False,
            summary_ar="إضافة حرف الجر zur.",
        )
        self.assertIsNotNone(turn1["id"])

        turns = get_turns()
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["corrected_german"], "Ich gehe zur Schule.")

        # Test single delete
        deleted = delete_turn(turn1["id"])
        self.assertTrue(deleted)
        self.assertEqual(len(get_turns()), 0)

        # Test bulk insert (Undo)
        bulk_data = [
            {"user_sentence": "Satz 1", "corrected_german": "Satz 1", "is_correct": True},
            {"user_sentence": "Satz 2", "corrected_german": "Satz 2", "is_correct": False},
        ]
        inserted = bulk_insert_turns(bulk_data)
        self.assertEqual(len(inserted), 2)
        self.assertEqual(len(get_turns()), 2)
        clear_turns()

    def test_clips_crud_and_import(self):
        clear_clips()
        clip = save_clip(
            text="aus diesem Grund",
            arabic_meaning="لهذا السبب",
            label="Redemittel",
            grammar_explanation="Inversion nach Konnektor",
            examples=[{"de": "Aus diesem Grund lerne ich.", "ar": "لهذا السبب أتعلم."}],
            synonyms=["deshalb", "daher"],
            is_open=True,
        )
        self.assertIsNotNone(clip["id"])
        self.assertEqual(clip["text"], "aus diesem Grund")

        # Test upsert by text case-insensitively
        clip_updated = save_clip(
            text="AUS DIESEM GRUND",
            label="B2 Redemittel",
        )
        self.assertEqual(clip_updated["id"], clip["id"])
        self.assertEqual(clip_updated["label"], "B2 Redemittel")

        # Test update
        updated = update_clip(clip["id"], arabic_meaning="لهذا السبب تحديداً")
        self.assertEqual(updated["arabic_meaning"], "لهذا السبب تحديداً")

        # Test bulk import
        imported = bulk_import_clips([
            {"text": "meiner Meinung nach", "arabic_meaning": "في رأيي"},
            {"text": "im Vergleich zu", "arabic_meaning": "مقارنة بـ"},
        ])
        self.assertEqual(imported, 2)
        all_clips = get_clips()
        self.assertEqual(len(all_clips), 3)

        # Clean
        delete_clip(clip["id"])
        clear_clips()
        self.assertEqual(len(get_clips()), 0)

    def test_ai_chat_crud(self):
        clear_ai_chat()
        chat = save_ai_chat(
            question="ما الفرق بين weil و denn؟",
            answer_ar="weil يرسل الفعل للمؤخرة، بينما denn لا يغير ترتيب الجملة.",
            german_highlight="weil (Nebensatz) vs denn (Hauptsatz)",
            examples=["Ich lerne, weil ich will.", "Ich lerne, denn ich will."],
        )
        self.assertIsNotNone(chat["id"])
        history = get_ai_chat()
        self.assertEqual(len(history), 1)
        self.assertIn("weil", history[0]["answer_ar"])
        clear_ai_chat()
        self.assertEqual(len(get_ai_chat()), 0)

    def test_api_endpoints_via_testclient(self):
        client = TestClient(app)

        # 1. Word endpoint (with cache pre-population)
        set_cached_word("aufmerksam", "aufmerksam", "منتبه / حريص", [{"de": "Sei aufmerksam!", "ar": "كن منتبهاً!"}])
        resp_word = client.post("/api/word", json={"word": "aufmerksam"})
        self.assertEqual(resp_word.status_code, 200)
        self.assertTrue(resp_word.json()["cached"])
        self.assertEqual(resp_word.json()["arabic_meaning"], "منتبه / حريص")

        # 2. Turns endpoints
        resp_turn = client.post("/api/turns", json={
            "user_sentence": "Hallo wie gehts",
            "corrected_german": "Hallo, wie geht's?",
            "is_correct": False,
        })
        self.assertEqual(resp_turn.status_code, 200)
        turn_id = resp_turn.json()["id"]

        resp_turns = client.get("/api/turns")
        self.assertEqual(resp_turns.status_code, 200)
        self.assertGreaterEqual(resp_turns.json()["total"], 1)

        resp_del_turn = client.delete(f"/api/turns/{turn_id}")
        self.assertEqual(resp_del_turn.status_code, 200)

        # 3. Clips endpoints
        resp_clip = client.post("/api/clips", json={
            "text": "Es kommt darauf an",
            "arabic_meaning": "هذا يعتمد",
        })
        self.assertEqual(resp_clip.status_code, 200)
        clip_id = resp_clip.json()["id"]

        resp_clips = client.get("/api/clips")
        self.assertEqual(resp_clips.status_code, 200)
        self.assertGreaterEqual(resp_clips.json()["total"], 1)

        resp_del_clip = client.delete(f"/api/clips/{clip_id}")
        self.assertEqual(resp_del_clip.status_code, 200)

        # 3b. Test creating clip without arabic_meaning (auto-translation from word cache)
        set_cached_word("Buch", "das Buch", "كتاب", [{"de": "Ich lese ein Buch.", "ar": "أنا أقرأ كتاباً."}])
        resp_auto_clip = client.post("/api/clips", json={"text": "Buch"})
        self.assertEqual(resp_auto_clip.status_code, 200)
        self.assertEqual(resp_auto_clip.json()["arabic_meaning"], "كتاب")
        client.delete(f"/api/clips/{resp_auto_clip.json()['id']}")

        # 4. Correction endpoint Cache hit
        cache_key = normalize_cache_key("Ich trinke Kaffee.", "B2")
        set_cached_correction(cache_key, "B2", {
            "corrected_text": "Ich trinke Kaffee.",
            "arabic_meaning": "أنا أشرب القهوة.",
            "is_correct": True,
            "summary_ar": "صحيحة.",
        })
        resp_corr = client.post("/api/correct", json={"text": "Ich trinke Kaffee.", "level": "B2"})
        self.assertEqual(resp_corr.status_code, 200)
        self.assertTrue(resp_corr.json()["cached"])
        self.assertLess(resp_corr.json()["elapsed_ms"], 50.0)

    def test_reference_sentence_correction_engine(self):
        """
        Tests the 4-layer correction engine on the reference sentence:
        Verifies logic_l1 (Arabic traps), grammar, silent ASR cleanup,
        conjunction preservation, and non-repetition in native_version.
        """
        ref_text = (
            "hallo und Bruder ich möchte mal mit dir sprechen bist du bereit für ein nettes Gespräch "
            "wir haben gestern vereinbart dass wir gerade ein nettes Gespräch führen wie gestern "
            "was hältst du davon wenn wir aber etwas anders machen weil ich gerade auf meinem Laptop Sitze okay sag mal wenn"
        )
        result = correct_sentence(ref_text, level="B2", tone="du")
        self.assertIn("direct_correction", result)
        self.assertIn("native_version", result)
        self.assertIn("errors", result)

        errors = result["errors"]

        # 1. auf meinem Laptop identified as logic_l1 with arabic_trap: true
        laptop_err = next((e for e in errors if "laptop" in e.get("original", "").lower()), None)
        self.assertIsNotNone(laptop_err, "auf meinem Laptop must be identified as an error")
        self.assertEqual(laptop_err.get("category"), "logic_l1")
        self.assertTrue(laptop_err.get("arabic_trap"))
        self.assertTrue(
            "am laptop" in laptop_err.get("correction", "").lower()
            or "vor meinem laptop" in laptop_err.get("correction", "").lower()
            or "an meinem laptop" in laptop_err.get("correction", "").lower()
        )

        # 2. etwas anders -> etwas anderes (grammar)
        anders_err = next((e for e in errors if "anders" in e.get("original", "").lower()), None)
        self.assertIsNotNone(anders_err, "etwas anders must be identified as an error")
        self.assertEqual(anders_err.get("category"), "grammar")
        self.assertIn("anderes", anders_err.get("correction", "").lower())

        # 3. wenn -> wann (grammar / style)
        wenn_err = next((e for e in errors if "wenn" in e.get("original", "").lower()), None)
        self.assertIsNotNone(wenn_err, "wenn/sag mal wenn must be identified as an error")
        self.assertIn(wenn_err.get("category"), ["grammar", "style"])
        self.assertIn("wann", wenn_err.get("correction", "").lower())

        # 4. Silent ASR cleanup: Sitze casing and punctuation are not counted in errors
        sitze_as_grammar = [
            e for e in errors
            if e.get("original", "").strip() == "Sitze" and e.get("category") == "grammar"
        ]
        self.assertEqual(len(sitze_as_grammar), 0, "Casing of Sitze should not be counted as a grammar error")

        # 5. Connector 'weil' preserved
        self.assertIn("weil", result["direct_correction"].lower())

        # 6. native_version does not repeat 'ein nettes Gespräch'
        native = result["native_version"].lower()
        self.assertLessEqual(native.count("nettes gespräch"), 1)

    def test_radar_and_history_endpoints_with_migration(self):
        """Verifies /api/radar and /api/history return intact data including arabic_traps."""
        client = TestClient(app)
        res_radar = client.get("/api/radar")
        self.assertEqual(res_radar.status_code, 200)
        data = res_radar.json()
        self.assertIn("arabic_traps_count", data)
        self.assertIn("categories", data)
        self.assertIn("total_corrections", data)

        res_hist = client.get("/api/history")
        self.assertEqual(res_hist.status_code, 200)
        hist_data = res_hist.json()
        self.assertIn("items", hist_data)

    def test_clips_is_special_upgrade_no_downgrade_and_toggle(self):
        """Verifies is_special creation, upgrade without duplicate, non-downgrade, and PATCH toggle."""
        client = TestClient(app)
        clear_clips()

        # 1. Save as normal clip
        r1 = client.post("/api/clips", json={"text": "unweigerlich", "arabic_meaning": "حتماً", "is_special": False})
        self.assertEqual(r1.status_code, 200)
        d1 = r1.json()
        self.assertFalse(d1["is_special"])
        clip_id = d1["id"]

        # 2. Upgrade same word via is_special=True (no duplicate)
        r2 = client.post("/api/clips", json={"text": "unweigerlich", "arabic_meaning": "حتماً", "is_special": True})
        self.assertEqual(r2.status_code, 200)
        d2 = r2.json()
        self.assertEqual(d2["id"], clip_id)
        self.assertTrue(d2["is_special"])
        self.assertTrue(d2["upgraded_to_special"])

        # 3. Normal save over special clip must NOT downgrade
        r3 = client.post("/api/clips", json={"text": "unweigerlich", "arabic_meaning": "حتماً", "is_special": False})
        self.assertEqual(r3.status_code, 200)
        d3 = r3.json()
        self.assertTrue(d3["is_special"])
        self.assertTrue(d3["already_existed"])
        self.assertTrue(d3["was_special"])

        # Confirm total count is 1 (no duplicate)
        all_clips = client.get("/api/clips").json()
        self.assertEqual(all_clips["total"], 1)
        self.assertEqual(all_clips["special_total"], 1)

        # 4. Toggle special off via PATCH /api/clips/{id}/special
        r4 = client.patch(f"/api/clips/{clip_id}/special", json={"is_special": False})
        self.assertEqual(r4.status_code, 200)
        self.assertFalse(r4.json()["is_special"])

        # 5. Toggle special back on
        r5 = client.patch(f"/api/clips/{clip_id}/special", json={"is_special": True})
        self.assertEqual(r5.status_code, 200)
        self.assertTrue(r5.json()["is_special"])

    def test_clips_usage_meta_persistence_and_batch_enrich(self):
        """Verifies usage_meta persistence on clips and POST /api/clips/enrich-usage backfill."""
        from unittest.mock import patch
        client = TestClient(app)
        clear_clips()

        meta = {
            "frequency": "rare",
            "context": "literary",
            "spoken_note": "تعبير أدبي رسمي بمعنى حتماً أو لا محالة",
            "headword_pos": "phrase",
            "quick_example": "Das führt unweigerlich zu Problemen.",
            "quick_example_ar": "هذا يؤدي حتماً إلى مشاكل.",
            "street_mode": "street_preferred",
            "street_alternative": "auf jeden Fall",
            "street_alt_pos": "phrase",
            "street_alt_meaning_ar": "بكل تأكيد",
            "street_alt_grammar": "بدون حرف جر ثابت",
            "street_alt_preposition": None,
            "street_usage_pct": 85,
            "work_vs_street": {
                "work_use_ar": "في المقالات والكتب والنصوص الرسمية.",
                "street_use_ar": "في الكلام اليومي مع الأصحاب للتأكيد.",
            },
            "meaning_scope_warning_ar": None,
            "street_example": "Das führt auf jeden Fall zu Problemen.",
            "street_example_ar": "هذا يؤدي بالتأكيد إلى مشاكل.",
        }
        r1 = client.post("/api/clips", json={
            "text": "unweigerlich",
            "arabic_meaning": "لا محالة",
            "usage_meta": meta,
        })
        self.assertEqual(r1.status_code, 200)
        d1 = r1.json()
        self.assertEqual(d1["usage_meta"]["frequency"], "rare")
        self.assertEqual(d1["usage_meta"]["usage_schema_version"], 7)
        self.assertEqual(d1["usage_meta"]["street_alternative"], "auf jeden Fall")
        self.assertEqual(d1["usage_meta"]["quick_example"], "Das führt unweigerlich zu Problemen.")

        # Save a clip directly in DB without usage_meta to test backfill
        from app.db import save_clip
        save_clip("Kühlschrank", arabic_meaning="ثلاجة")

        mocked_map = {
            "Kühlschrank": {
                "usage_schema_version": 7,
                "frequency": "daily",
                "context": "street",
                "spoken_note": "كلمة يومية أساسية لأجهزة المطبخ والبيت",
                "headword_pos": "noun",
                "quick_example": "Die Milch ist im Kühlschrank.",
                "quick_example_ar": "اللبن في الثلاجة.",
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
        with patch("app.main.analyze_usage_batch", return_value=mocked_map):
            r_enrich = client.post("/api/clips/enrich-usage", json={"limit": 20})
        self.assertEqual(r_enrich.status_code, 200)
        self.assertGreaterEqual(r_enrich.json()["enriched_count"], 1)

        # Failed AI batch ({}) must leave existing valid clip data untouched
        with patch("app.main.analyze_usage_batch", return_value={}):
            r_fail = client.post("/api/clips/enrich-usage")
            self.assertEqual(r_fail.status_code, 200)

        all_clips = client.get("/api/clips").json()["items"]
        kuhl = next(c for c in all_clips if c["text"] == "Kühlschrank")
        self.assertEqual(kuhl["usage_meta"]["frequency"], "daily")
        self.assertEqual(kuhl["usage_meta"]["context"], "street")
        self.assertEqual(kuhl["usage_meta"]["usage_schema_version"], 7)
        self.assertEqual(kuhl["usage_meta"]["street_mode"], "original_is_natural")
        self.assertEqual(kuhl["usage_meta"]["quick_example"], "Die Milch ist im Kühlschrank.")

        from app.gemini_service import (
            is_clean_same_sentence_swap,
            is_usage_meta_valid_v6,
            normalize_usage_meta,
            sanitize_street_alternative,
        )
        from app.preposition_service import _clean_tip
        self.assertIsNone(sanitize_street_alternative("abجات erledigen", "abarbeiten"))
        self.assertIsNone(sanitize_street_alternative("abdichten", "ab/dichten"))
        self.assertIsNone(sanitize_street_alternative("mir steht ... zu", "Anspruch haben auf + AKK", "phrase", "verb"))
        self.assertIsNone(sanitize_street_alternative("sieht gut aus", "ansprechend", "adjective", "verb"))
        self.assertEqual(sanitize_street_alternative("es kurz machen", "ab/kürzen", "verb", "verb"), "es kurz machen")
        self.assertEqual(sanitize_street_alternative("lange", "ausgiebig", "adjective", "adjective"), "lange")
        self.assertIn("Anspruch haben", _clean_tip("التعبيرspruch haben", [{"preposition": "auf", "case_short": "+A"}]))
        self.assertIsNone(normalize_usage_meta({
            "frequency": "medium", "context": "work",
            "spoken_note": "مفردة شائعة في الحياة اليومية.",
            "quick_example": "Der Vertrag ist abgeschlossen.",
            "quick_example_ar": "العقد مكتمل.",
            "street_mode": "original_is_natural",
        }, text="abgeschlossen"))

        # Same-sentence drop-in swap validation (#76 ausgiebig, #77 aus/helfen +, #78 der Auslauf)
        self.assertTrue(is_clean_same_sentence_swap(
            "Wir haben das Thema ausgiebig diskutiert.",
            "Wir haben das Thema lange diskutiert.",
            headword="ausgiebig",
            alt_word="lange",
        ))
        self.assertFalse(is_clean_same_sentence_swap(
            "Wir haben das Thema ausgiebig diskutiert.",
            "Wir haben lange darüber gesprochen.",
            headword="ausgiebig",
            alt_word="lange",
        ))
        self.assertTrue(is_clean_same_sentence_swap(
            "Kannst du mir heute im Büro kurz aushelfen?",
            "Kannst du mir heute im Büro kurz helfen?",
            headword="aus/helfen +",
            alt_word="helfen",
        ))
        self.assertFalse(is_clean_same_sentence_swap(
            "Kannst du mir heute im Büro kurz aushelfen?",
            "Kannst du mir kurz helfen?",
            headword="aus/helfen +",
            alt_word="helfen",
        ))

        norm_pref = normalize_usage_meta({
            "frequency": "medium",
            "context": "work",
            "spoken_note": "تُستخدم للحديث عن عمل أو نقاش بشكل مفصل.",
            "headword_pos": "adjective",
            "quick_example": "Wir haben das Thema ausgiebig diskutiert.",
            "quick_example_ar": "ناقشنا الموضوع باستفاضة.",
            "street_mode": "street_preferred",
            "street_alternative": "lange",
            "street_alt_pos": "adjective",
            "street_alt_meaning_ar": "طويلاً / لفترة طويلة",
            "street_alt_grammar": "ظرف يصف الفعل بدون حرف جر (+D) dative",
            "street_alt_preposition": None,
            "street_usage_pct": 85,
            "work_vs_street": {
                "work_use_ar": "في الاجتماعات الرسمية والتقارير.",
                "street_use_ar": "في الكلام اليومي مع الأصدقاء.",
            },
            "meaning_scope_warning_ar": "تنبيه: تنبيه المعنى: للمدة أو التفصيل.",
            "street_example": "Wir haben das Thema lange diskutiert.",
            "street_example_ar": "ناقشنا الموضوع لفترة طويلة.",
        }, text="ausgiebig")
        self.assertIsNotNone(norm_pref)
        self.assertEqual(norm_pref["usage_schema_version"], 7)
        self.assertEqual(norm_pref["street_mode"], "street_preferred")
        self.assertEqual(norm_pref["street_alternative"], "lange")
        self.assertEqual(norm_pref["street_alt_pos"], "adjective")
        self.assertIsNone(norm_pref["pos_shift_note_ar"])
        self.assertEqual(norm_pref["street_usage_pct"], 85)
        self.assertNotIn("dative", (norm_pref["street_alt_grammar"] or "").lower())
        self.assertIn("(+D)", norm_pref["street_alt_grammar"] or "")
        self.assertFalse((norm_pref["meaning_scope_warning_ar"] or "").startswith("تنبيه"))
        self.assertTrue(is_usage_meta_valid_v6(norm_pref, "ausgiebig"))

        # Same-POS both_fine (<70%) preserves #78 der Auslauf -> die Bewegung drop-in swap
        norm_both = normalize_usage_meta({
            "frequency": "medium",
            "context": "street",
            "spoken_note": "حرية الحركة أو خروج الحيوانات/الأطفال للعب.",
            "headword_pos": "noun",
            "quick_example": "Der Hund braucht täglich viel Auslauf.",
            "quick_example_ar": "الكلب يحتاج يومياً لحركة كثيرة بالخارج.",
            "street_mode": "street_preferred",
            "street_alternative": "die Bewegung",
            "street_alt_pos": "noun",
            "street_alt_meaning_ar": "الحركة / التريض",
            "street_alt_grammar": "اسم مؤنث مفرد",
            "street_alt_preposition": None,
            "street_usage_pct": 60,
            "work_vs_street": {
                "work_use_ar": "في وصفات تربية الحيوانات والتقارير البيطرية.",
                "street_use_ar": "في الكلام اليومي عن المشي والحركة.",
            },
            "street_example": "Der Hund braucht täglich viel Bewegung.",
            "street_example_ar": "الكلب يحتاج يومياً لحركة كثيرة.",
        }, text="der Auslauf")
        self.assertIsNotNone(norm_both)
        self.assertEqual(norm_both["street_mode"], "both_fine")
        self.assertEqual(norm_both["street_alt_pos"], "noun")
        self.assertIsNone(norm_both["pos_shift_note_ar"])

        # Cross-POS switch (noun -> verb) MUST be rejected/downgraded cleanly to original_is_natural
        cross_pos = normalize_usage_meta({
            "frequency": "daily",
            "context": "work",
            "spoken_note": "اسم رسمي لإلغاء التسجيل.",
            "headword_pos": "noun",
            "quick_example": "Die Abmeldung dauert zwei Tage.",
            "quick_example_ar": "إلغاء التسجيل يستغرق يومين.",
            "street_mode": "street_preferred",
            "street_alternative": "sich abmelden",
            "street_alt_pos": "verb",
            "street_alt_meaning_ar": "يلغي تسجيله",
            "street_usage_pct": 85,
            "work_vs_street": {
                "work_use_ar": "في الاستمارات.",
                "street_use_ar": "في الكلام اليومي.",
            },
            "street_example": "Ich melde mich ab.",
            "street_example_ar": "ألغي تسجيلي.",
        }, text="die Abmeldung")
        self.assertIsNotNone(cross_pos)
        self.assertEqual(cross_pos["street_mode"], "original_is_natural")
        self.assertIsNone(cross_pos["street_alternative"])

        # Ban literal '/' inside German example sentences & fake formal street labels ('differieren')
        self.assertIsNone(sanitize_street_alternative("differieren", "ab/weichen", "verb", "verb"))
        self.assertIsNone(normalize_usage_meta({
            "frequency": "daily",
            "context": "work",
            "spoken_note": "بمعنى ينحرف عن المعيار.",
            "headword_pos": "verb",
            "quick_example": "Die Ergebnisse ab/weichen stark von der Norm.",
            "quick_example_ar": "النتائج تختلف بقوة عن المعيار.",
            "street_mode": "original_is_natural",
        }, text="ab/weichen"))

    def test_gender_highlighter_palette_and_legend_v25(self):
        """Ensures updated 3-color gender highlighter CSS, anti-clipping toolbar wrap, clean 429 retry UI, synonym swap & Arabic meaning UI, and v41 exist."""
        from pathlib import Path
        static_dir = Path(__file__).resolve().parent.parent / "app" / "static"
        css_text = (static_dir / "styles.css").read_text(encoding="utf-8")
        html_text = (static_dir / "index.html").read_text(encoding="utf-8")
        js_text = (static_dir / "app.js").read_text(encoding="utf-8")

        for token in [".gender-der", ".gender-das", ".gender-die", "#dbeafe", "#bbf7d0", "#14532d", "#4ade80", "#ffe4e6", "#1e293b", ".starter-ex-box", ".usage-pos-shift-inline", ".usage-street-box", ".usage-street-ex-row", ".usage-street-why-sit", ".usage-work-label", ".usage-scope-warn", ".bidi-de", ".syn-chip", ".syn-meaning-ar", ".syn-swap-btn", ".syn-other-ctx-pill", ".syn-pct-high", ".syn-reg-street", ".syn-diff-popover", "flex-direction: column", "overflow-wrap: anywhere", ".assistant-retry-btn"]:
            self.assertIn(token, css_text)
        self.assertIn("(v57)", html_text)
        self.assertIn("styles.css?v=63.0", html_text)
        self.assertIn("app.js?v=63.0", html_text)
        self.assertIn("DE Coach", html_text)
        self.assertIn("toggle-coach-menu-btn", html_text)
        self.assertIn("coach-tools-drawer", html_text)
        self.assertIn("silence-delay-select", html_text)
        self.assertIn("tab-btn-fast", html_text)
        self.assertIn("fast-words-bar", html_text)
        self.assertIn("mode-tab-correct", html_text)
        self.assertIn("mode-tab-de-ar", html_text)
        self.assertIn("mode-tab-ar-de", html_text)
        self.assertIn("input-primary-row", html_text)
        self.assertNotIn("input-stop-row", html_text)
        self.assertIn("btn-icon-compact", html_text)
        self.assertIn("btn-mic-stop", html_text)
        self.assertIn("btn-stop-speech", html_text)
        self.assertIn("chk-auto-correct", html_text)
        self.assertIn("chk-continuous-mic", html_text)
        self.assertIn("chk-auto-tts", html_text)
        self.assertIn("⚡ صحّح", html_text)
        self.assertIn("direct-translate-card", html_text)
        self.assertIn("btn-direct-bridge", html_text)
        self.assertIn("submitDirectTranslation", js_text)
        self.assertIn("DIRECT_TRANS_FINAL_COALESCE_MS = 150", js_text)
        self.assertIn("DIRECT_TRANS_PAUSE_DEBOUNCE_MS = 500", js_text)
        self.assertIn("buildDirectTranslationKey", js_text)
        self.assertIn("flushPendingDirectTranslationIfAny", js_text)
        self.assertIn("lastTranslatedKey", js_text)
        self.assertIn("directTransInFlightKey", js_text)
        self.assertIn("isDirectTranslationMode", js_text)
        self.assertIn("matchesResetVoiceCommand", js_text)
        self.assertIn("matchLanguageSwitchCommand", js_text)
        self.assertIn("detectDominantTextScript", js_text)
        self.assertIn("resetConversationWorkspace", js_text)
        self.assertIn("mic-heard-pill", html_text)
        self.assertIn(".mic-heard-pill", css_text)
        self.assertIn("updateMicHeardPreview", js_text)
        self.assertIn("micSessionId", js_text)
        self.assertIn("lastVoiceCmdTimestamp", js_text)
        self.assertIn("triggerCleanVoiceReset", js_text)
        self.assertIn("TAIL_DE_TO_AR_RE", js_text)
        self.assertIn("TAIL_AR_TO_DE_RE", js_text)
        self.assertIn(".replace(/ى/g, 'ي')", js_text)
        self.assertIn("KeyS", js_text)
        self.assertIn("KeyX", js_text)
        self.assertIn("switchActiveMicLanguage", js_text)
        self.assertIn("playVoiceCue", js_text)
        self.assertIn("pendingVoiceCue", js_text)
        self.assertIn("arabi", js_text)
        self.assertIn("arabie", js_text)
        self.assertIn("araby", js_text)
        self.assertIn("deutsch", js_text)
        self.assertIn("speechResultOffset", js_text)
        self.assertIn("🧹 تم تصفير المحادثة", js_text)
        self.assertIn("🇪🇬 المايك العربي جاهز", js_text)
        self.assertIn("🇩🇪 المايك الألماني جاهز", js_text)
        self.assertIn("enforceBrowserMicLock", js_text)
        self.assertNotIn("transcribeBlobWithWhisper", js_text)
        for removed_tok in ["examples-quick-bar", "btn-sample", "btn-engine-whisper", "btn-engine-browser", "mic-state-label", "btn-diag-mic", "session-stats-bar", "live-modes-bar", "status-bar", "ترجمة فورية — بدون تصحيح أو استهلاك Gemini"]:
            self.assertNotIn(removed_tok, html_text)
        self.assertIn("⚡ تصحيح سريع", html_text)
        self.assertIn("☰ أدوات وأقسام", html_text)
        self.assertNotIn("مُدرّب الألمانية السياقي المتطور", html_text)
        self.assertIn("setCoachMenuOpen", js_text)
        self.assertIn("fetchCorrectionDetailsAsync", js_text)
        self.assertIn("submitFastStreamCorrection", js_text)
        self.assertIn("switchSec3Tab", js_text)
        self.assertIn("MIC_IDLE_AUTOSTOP_MS = 10000", js_text)
        self.assertIn("flushPendingTranscriptAndAutoStopMic", js_text)
        self.assertIn("rec.onsoundstart", js_text)
        self.assertIn("تم إيقاف المايك تلقائياً بعد 10 ثوانٍ من الصمت", js_text)
        self.assertIn("🔄 إعادة المحاولة", js_text)
        ver_res = TestClient(app).get("/api/version")
        self.assertEqual(ver_res.status_code, 200)
        self.assertEqual(ver_res.json().get("version"), "v57")
        self.assertIn("btn-enrich-clips", html_text)
        self.assertIn("enrichMissingClipsOnDemand", js_text)
        self.assertIn("renderClipSynonymsHTML", js_text)
        self.assertIn("/api/clips/enrich-synonyms", js_text)
        self.assertIn("🔁 تركب هنا", js_text)
        self.assertIn("⚠️ لسياق آخر", js_text)
        self.assertIn("RATE_LIMIT_CLEAN_AR", js_text)
        self.assertIn("🔄 إعادة المحاولة", js_text)
        self.assertIn("insp-usage-slot", html_text)
        self.assertIn("gender-legend-bar", html_text)
        self.assertIn("detectGermanNounGender", js_text)
        self.assertIn("renderUsageMetaHTML", js_text)
        self.assertIn("renderStarterExampleHTML", js_text)
        self.assertIn("formatMixedArabicHTML", js_text)
        self.assertIn("isUsageMetaV6Complete", js_text)
        self.assertIn("🗣️ في الشارع أكتر", js_text)
        self.assertIn("⚖️ الاتنين شغالين", js_text)
        self.assertIn("💼 العمل:", js_text)
        self.assertIn("🗣️ الشارع:", js_text)
        self.assertIn("usage-street-box", js_text)
        self.assertIn("cleanSpokenStreetAlt", js_text)

    def test_card1_compact_stop_icons_and_collapsed_sec2_behavior(self):
        """Verify Card 1 compact stop buttons on left, default-collapsed Panel #2, click toggle, and JS syntax."""
        import subprocess
        from pathlib import Path

        static_dir = Path(__file__).resolve().parent.parent / "app" / "static"
        html_text = (static_dir / "index.html").read_text(encoding="utf-8")
        css_text = (static_dir / "styles.css").read_text(encoding="utf-8")
        js_text = (static_dir / "app.js").read_text(encoding="utf-8")

        # 1. Node syntax check on app.js
        chk = subprocess.run(["node", "--check", str(static_dir / "app.js")], text=True, capture_output=True)
        self.assertEqual(chk.returncode, 0, chk.stderr)

        # 2. Card 1 single action row: stop icons live inside .actions-group (not under mic buttons)
        self.assertNotIn("input-stop-row", html_text)
        row_start = html_text.index('<div class="input-primary-row">')
        row_end = html_text.index('<div id="direct-translate-card"', row_start)
        row_html = html_text[row_start:row_end]
        act_idx = row_html.index('<div class="actions-group">')
        mics_html = row_html[:act_idx]
        actions_html = row_html[act_idx:]
        self.assertIn('id="btn-mic-de"', mics_html)
        self.assertIn('id="btn-mic-ar"', mics_html)
        self.assertNotIn('id="btn-mic-stop"', mics_html)
        self.assertNotIn('id="btn-stop-speech"', mics_html)
        self.assertIn('id="btn-mic-stop"', actions_html)
        self.assertIn('id="btn-stop-speech"', actions_html)
        self.assertIn('btn-icon-compact btn-mic-stop', actions_html)
        self.assertIn('btn-icon-compact btn-stop-voice', actions_html)

        # 3. Panel #2 collapsed by default + collapsible CSS + toggle helper wired to click & correction finish
        self.assertIn('<section id="sec-2" class="section-card sec-2 is-collapsed">', html_text)
        self.assertIn('id="sec2-toggle-header"', html_text)
        self.assertIn('aria-expanded="false"', html_text)
        self.assertIn('id="sec2-error-count-badge"', html_text)
        self.assertIn('id="sec2-collapse-chevron"', html_text)
        self.assertIn('id="sec2-collapsible-body"', html_text)
        self.assertIn('.sec-2.is-collapsed .sec2-collapsible-body', css_text)
        self.assertIn('.btn-icon-compact', css_text)
        self.assertIn('setSection2Expanded(false)', js_text)
        self.assertIn('sec2ToggleHeader.addEventListener', js_text)

        # 4. Runtime Node check exercising setSection2Expanded, header click toggle, and copy-original stopPropagation
        fn_idx = js_text.index("function setSection2Expanded(")
        fn_end = js_text.index("// Toast", fn_idx)
        helper_src = js_text[fn_idx:fn_end]
        node_test = f"""
const assert = require('assert');
const classes = new Set(['section-card', 'sec-2', 'is-collapsed']);
const headerAttrs = {{ 'aria-expanded': 'false' }};
const bodyAttrs = {{}};
const chevAttrs = {{}};
const state = {{ sec2Expanded: false }};
const sec2Section = {{ classList: {{ toggle: (cls, force) => force ? classes.add(cls) : classes.delete(cls) }} }};
const sec2ToggleHeader = {{ setAttribute: (k, v) => {{ headerAttrs[k] = String(v); }} }};
const sec2CollapsibleBody = {{ setAttribute: (k, v) => {{ bodyAttrs[k] = String(v); }} }};
const sec2CollapseChevron = {{ setAttribute: (k, v) => {{ chevAttrs[k] = String(v); }} }};
{helper_src}
setSection2Expanded(false);
assert.strictEqual(classes.has('is-collapsed'), true);
assert.strictEqual(headerAttrs['aria-expanded'], 'false');
setSection2Expanded(true);
assert.strictEqual(classes.has('is-collapsed'), false);
assert.strictEqual(headerAttrs['aria-expanded'], 'true');
assert.strictEqual(bodyAttrs['aria-hidden'], 'false');
setSection2Expanded(false);
assert.strictEqual(classes.has('is-collapsed'), true);
assert.strictEqual(headerAttrs['aria-expanded'], 'false');
assert.strictEqual(bodyAttrs['aria-hidden'], 'true');
console.log('COACH_SEC2_COLLAPSE_OK');
"""
        node_res = subprocess.run(["node", "-"], input=node_test, text=True, capture_output=True)
        self.assertEqual(node_res.returncode, 0, node_res.stderr)
        self.assertIn("COACH_SEC2_COLLAPSE_OK", node_res.stdout)
        self.assertIn("renderPrepositionMetaHTML", js_text)
        self.assertIn("renderDeepExplainBodyHTML", js_text)
        self.assertIn("deep-ask-form", js_text)
        self.assertIn("if (mode === 'direct_only' || !hasPrep) return '';", js_text)
        self.assertIn("⚠️ يحتاج حرف جر ثابت", js_text)
        self.assertIn("🔗 حرف جر شائع", js_text)
        self.assertNotIn("✅ تُستخدم مباشرة بدون حرف جر", js_text)
        self.assertNotIn("✓ تُستخدم مباشرة بدون حرف جر", js_text)
        for cls in [".prep-guide-box", ".prep-mode-direct", ".prep-mode-hybrid", ".prep-mode-required", ".btn-explain-deeper", "#f7f1eb", "#f5f0ff", "#6d28d9", "#fff2e6", "#c2410c", "#1e293b"]:
            self.assertIn(cls, css_text)
        hybrid_idx = css_text.index(".prep-mode-hybrid")
        hybrid_slice = css_text[hybrid_idx:hybrid_idx + 450]
        self.assertNotIn("#FFF7ED", hybrid_slice)
        self.assertNotIn("#EA580C", hybrid_slice)

    def test_clips_by_text_special_slash_dedup_and_toggle(self):
        """Verifies slash-normalized deduplication (ab/brennen == abbrennen) and /api/clips/by-text/special."""
        client = TestClient(app)
        clear_clips()

        r1 = client.post("/api/clips", json={"text": "ab/brennen", "arabic_meaning": "يحترق بالكامل", "is_special": False})
        self.assertEqual(r1.status_code, 200)
        self.assertFalse(r1.json()["is_special"])

        # Saving abbrennen with is_special=True must upgrade existing entry without duplicating
        r2 = client.post("/api/clips", json={"text": "abbrennen", "arabic_meaning": "يحترق بالكامل", "is_special": True})
        self.assertEqual(r2.status_code, 200)
        self.assertTrue(r2.json()["is_special"])
        self.assertEqual(r2.json()["id"], r1.json()["id"])

        all_clips = client.get("/api/clips").json()
        self.assertEqual(all_clips["total"], 1)

        # Toggle OFF by text (using slashless form)
        r3 = client.patch("/api/clips/by-text/special", json={"text": "abbrennen", "is_special": False})
        self.assertEqual(r3.status_code, 200)
        self.assertTrue(r3.json()["found"])
        self.assertFalse(r3.json()["clip"]["is_special"])

        # Toggle ON by text
        r4 = client.patch("/api/clips/by-text/special", json={"text": "ab/brennen", "is_special": True})
        self.assertEqual(r4.status_code, 200)
        self.assertTrue(r4.json()["clip"]["is_special"])

    def test_clips_preposition_meta_and_enrich_no_false_positive(self):
        """Verifies strict preposition_meta on clips and /api/clips/enrich-prepositions."""
        from app.db import save_clip
        client = TestClient(app)
        clear_clips()

        save_clip("sich freuen", arabic_meaning="يفرح")
        save_clip("abschließen", arabic_meaning="يُنهي / يختم")
        save_clip("abarbeiten", arabic_meaning="ينجز عملاً متراكماً")
        c_aus = save_clip("aus/setzen", arabic_meaning="يوقف مؤقتاً / ينتقد")
        save_clip("sich aus/setzen", arabic_meaning="يعرّض نفسه لخطر")

        r_enrich = client.post("/api/clips/enrich-prepositions")
        self.assertEqual(r_enrich.status_code, 200)
        items = r_enrich.json()["items"]

        freuen = next(c for c in items if c["text"] == "sich freuen")
        self.assertEqual(freuen["preposition_meta"]["schema_version"], 3)
        self.assertEqual(freuen["preposition_meta"]["usage_mode"], "required_prep")
        self.assertTrue(freuen["preposition_meta"]["has_preposition"])
        preps = {x["preposition"]: x["case_short"] for x in freuen["preposition_meta"]["items"]}
        self.assertEqual(preps.get("auf"), "+A")
        self.assertEqual(preps.get("über"), "+A")
        self.assertTrue(freuen["preposition_meta"]["pattern_tip_ar"].startswith("💡"))

        aussetzen = next(c for c in items if c["text"] == "aus/setzen")
        self.assertEqual(aussetzen["preposition_meta"]["schema_version"], 3)
        self.assertEqual(aussetzen["preposition_meta"]["usage_mode"], "direct_plus_common_prep")
        self.assertIn("Die Bank setzt die Zahlung", aussetzen["preposition_meta"]["direct_example"])
        self.assertTrue(aussetzen["preposition_meta"]["direct_example_ar"])
        aus_preps = [x["preposition"] for x in aussetzen["preposition_meta"]["items"]]
        self.assertNotIn("ohne", aus_preps)
        self.assertEqual(aus_preps, ["an"])
        self.assertEqual(aussetzen["preposition_meta"]["items"][0]["formula"], "etwas an (+D) auszusetzen haben")
        self.assertTrue(aussetzen["preposition_meta"]["items"][0]["mini_example_ar"])

        sich_aus = next(c for c in items if c["text"] == "sich aus/setzen")
        self.assertEqual(sich_aus["preposition_meta"]["schema_version"], 3)
        self.assertTrue(sich_aus["preposition_meta"]["is_reflexive"])
        self.assertEqual(sich_aus["preposition_meta"]["usage_mode"], "direct_only")
        self.assertNotIn("حرف جر انعكاسي", sich_aus["preposition_meta"]["direct_note_ar"])
        self.assertNotIn("etwas / jemanden sich", sich_aus["preposition_meta"]["direct_pattern"])

        absch = next(c for c in items if c["text"] == "abschließen")
        self.assertEqual(absch["preposition_meta"]["schema_version"], 3)
        self.assertEqual(absch["preposition_meta"]["usage_mode"], "direct_plus_common_prep")
        self.assertTrue(absch["preposition_meta"]["direct_pattern"])
        self.assertEqual(absch["preposition_meta"]["items"][0]["preposition"], "mit")
        self.assertEqual(absch["preposition_meta"]["items"][0]["strength"], "common")

        abarbeiten = next(c for c in items if c["text"] == "abarbeiten")
        self.assertIsNotNone(abarbeiten["preposition_meta"])
        self.assertEqual(abarbeiten["preposition_meta"]["schema_version"], 3)
        self.assertEqual(abarbeiten["preposition_meta"]["usage_mode"], "direct_only")
        self.assertTrue(abarbeiten["preposition_meta"]["direct_pattern"])
        self.assertTrue(abarbeiten["preposition_meta"]["direct_note_ar"])
        self.assertFalse(abarbeiten["preposition_meta"]["has_preposition"])
        self.assertEqual(abarbeiten["preposition_meta"]["items"], [])

        # Test permanent Explain Deeper endpoint + caching
        from unittest.mock import patch
        mocked_deep = {
            "summary_ar": "ملخص تجريبي",
            "meanings": [{"title_ar": "إيقاف مؤقت", "pattern": "etwas (+A) aussetzen", "example_de": "Die Bank setzt die Zahlung aus.", "example_ar": "البنك يوقف الدفع."}],
            "reflexive_note_ar": None,
            "common_mistake_ar": "تجنب إضافة ohne",
        }
        with patch("app.main.generate_deep_explain", return_value=mocked_deep):
            d1 = client.post(f"/api/clips/{c_aus['id']}/explain-deeper")
        self.assertEqual(d1.status_code, 200)
        self.assertFalse(d1.json()["cached"])
        # Test ZERO lazy fallback when Gemini key missing / fails
        from app.preposition_service import analyze_prepositions_batch, normalize_preposition_meta
        self.assertIsNone(normalize_preposition_meta({}, word="unknownclipxyz", arabic="مجهول"))
        with patch("app.preposition_service.GEMINI_API_KEY", ""):
            empty_res = analyze_prepositions_batch(["unknownclipxyz"])
            self.assertNotIn("unknownclipxyz", empty_res)

        d2 = client.post(f"/api/clips/{c_aus['id']}/explain-deeper")
        self.assertEqual(d2.status_code, 200)
        self.assertTrue(d2.json()["cached"])
        self.assertEqual(d2.json()["deep_explain"]["summary_ar"], "ملخص تجريبي")

    def test_rare_word_street_alt_and_clip_synonym_meta_v37(self):
        """Verifies Schema v7 rare anti-stuffing + Synonym Schema v2 (meaning_ar, POS lock, same-sentence swap) & persistence."""
        from unittest.mock import patch
        from app.db import save_clip
        from app.gemini_service import is_usage_meta_valid_v6, normalize_usage_meta
        from app.synonym_service import is_synonym_meta_valid, normalize_synonym_meta_list

        # Anti-stuffing: rare word with NO same-POS drop-in cleanly allows original_is_natural
        rare_clean = normalize_usage_meta({
            "frequency": "rare",
            "context": "technical",
            "spoken_note": "مصطلح طبي أو كيميائي للزيوت الطيارة.",
            "headword_pos": "adjective",
            "quick_example": "Ätherische Öle werden oft inhaliert.",
            "quick_example_ar": "الزيوت العطرية تُستنشق كثيراً.",
            "street_mode": "original_is_natural",
            "street_alternative": None,
        }, text="ätherisch")
        self.assertIsNotNone(rare_clean)
        self.assertEqual(rare_clean["usage_schema_version"], 7)
        self.assertEqual(rare_clean["street_mode"], "original_is_natural")
        self.assertTrue(is_usage_meta_valid_v6(rare_clean, word="ätherisch"))

        expected = ["ausführlich", "reichlich", "gründlich"]
        norm_syn = normalize_synonym_meta_list(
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
                    "diff_ar": "تركز على شرح كل النقاط بالتفصيل في التقارير والاجتماعات.",
                },
                {
                    "word": "reichlich",
                    "meaning_ar": "بوفرة / بكثرة",
                    "pos": "adjective",
                    "same_pos": True,
                    "match_pct": 55,
                    "register": "both",
                    "fits_main_sentence": True,  # Lies: rewritten unrelated sentence must be rejected to False!
                    "swapped_example": "Es gibt reichlich Wasser.",
                    "swapped_example_ar": "يوجد ماء بوفرة.",
                    "diff_ar": "تُستخدم للكميات كالوقت والطعام وليس للنقاش.",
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
                    "diff_ar": "تعني فحص ومناقشة الموضوع بدقة شديدة.",
                },
            ],
            expected,
            headword="ausgiebig",
            headword_pos="adjective",
            quick_example="Wir haben das Thema ausgiebig diskutiert.",
        )
        self.assertIsNotNone(norm_syn)
        self.assertEqual(norm_syn[0]["schema_version"], 3)
        self.assertEqual(norm_syn[0]["meaning_ar"], "بالتفصيل")
        self.assertTrue(norm_syn[0]["fits_main_sentence"])
        # Bad rewrite for reichlich MUST be forced to fits_main_sentence=False & swapped_example=None
        self.assertFalse(norm_syn[1]["fits_main_sentence"])
        self.assertIsNone(norm_syn[1]["swapped_example"])
        self.assertTrue(norm_syn[2]["fits_main_sentence"])
        self.assertTrue(is_synonym_meta_valid(
            norm_syn, expected, headword="ausgiebig", headword_pos="adjective", quick_example="Wir haben das Thema ausgiebig diskutiert."
        ))

        client = TestClient(app)
        clear_clips()
        c = save_clip(
            "ausgiebig",
            arabic_meaning="بإسهاب / بوفرة",
            synonyms=expected,
            usage_meta={
                "usage_schema_version": 7,
                "frequency": "medium",
                "context": "work",
                "spoken_note": "بشكل مفصل ومطوّل.",
                "headword_pos": "adjective",
                "quick_example": "Wir haben das Thema ausgiebig diskutiert.",
                "quick_example_ar": "ناقشنا الموضوع باستفاضة.",
                "street_mode": "original_is_natural",
            },
        )
        with patch("app.main.analyze_synonyms_batch", return_value={c["id"]: norm_syn}):
            res = client.post("/api/clips/enrich-synonyms")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["enriched_count"], 1)
        items = client.get("/api/clips").json()["items"]
        self.assertEqual(items[0]["synonym_meta"][0]["meaning_ar"], "بالتفصيل")
        self.assertTrue(items[0]["synonym_meta"][0]["fits_main_sentence"])
        self.assertFalse(items[0]["synonym_meta"][1]["fits_main_sentence"])

    def test_ask_429_clean_arabic_message_and_key_rotation_cooldown_v38(self):
        """Verifies /api/ask returns HTTP 429 with clean Arabic message (no raw JSON dump) and key rotation cooldown skips 429 keys."""
        import os
        from types import SimpleNamespace
        from unittest.mock import patch
        from app.gemini_keys import (
            GeminiRateLimitError,
            RATE_LIMIT_ARABIC_MSG,
            clear_cooldowns,
            generate_with_key_rotation,
        )

        clear_cooldowns()
        try:
            client = TestClient(app)
            # 1. /api/ask on 429 returns clean Arabic message (NO raw JSON dump or traceback)
            with patch("app.main.ask_assistant", side_effect=GeminiRateLimitError()):
                resp = client.post("/api/ask", json={"question": "ما الفرق بين wenn و als؟", "current_sentence": ""})
            self.assertEqual(resp.status_code, 429)
            detail = resp.json()["detail"]
            self.assertIn("15 طلب/دقيقة", detail)
            self.assertNotIn("RESOURCE_EXHAUSTED", detail)
            self.assertNotIn("{", detail)

            # 2. Multi-key rotation + cooldown skips exhausted key immediately
            seen_calls = []

            def fake_factory(api_key):
                class _Models:
                    def generate_content(self, model, contents, config):
                        seen_calls.append((api_key, model))
                        if api_key == "bad_key":
                            raise Exception("429 RESOURCE_EXHAUSTED")
                        return SimpleNamespace(text='{"answer_ar": "ok"}')

                return SimpleNamespace(models=_Models())

            with patch.dict(os.environ, {"GEMINI_API_KEYS": "bad_key,good_key", "GEMINI_API_KEY": "bad_key"}, clear=False):
                out, _ = generate_with_key_rotation(
                    "bad_key",
                    ["gemini-3.1-flash-lite"],
                    fake_factory,
                    contents="hi",
                    config=None,
                )
                self.assertEqual(out, '{"answer_ar": "ok"}')
                self.assertEqual(seen_calls, [("bad_key", "gemini-3.1-flash-lite"), ("good_key", "gemini-3.1-flash-lite")])

                seen_calls.clear()
                out2, _ = generate_with_key_rotation(
                    "bad_key",
                    ["gemini-3.1-flash-lite"],
                    fake_factory,
                    contents="hi2",
                    config=None,
                )
                self.assertEqual(out2, '{"answer_ar": "ok"}')
                self.assertEqual(seen_calls, [("good_key", "gemini-3.1-flash-lite")])
        finally:
            clear_cooldowns()

    def test_v42_grammar_guards_quick_translate_and_tts(self):
        """Verifies duplicate-word & V2 guards, headword_usage_pct, when_short_ar, /api/translate/quick & /api/tts."""
        import uuid
        from unittest.mock import AsyncMock, MagicMock, patch
        from app.db import get_connection
        from app.fast_media import TTS_CACHE_DIR, get_tts_cache_key
        from app.gemini_service import (
            _looks_like_conjugated_sentence,
            is_clean_same_sentence_swap,
            is_usage_meta_valid_v6,
            normalize_usage_meta,
        )
        from app.synonym_service import is_synonym_meta_valid, normalize_synonym_meta_list

        self.assertFalse(_looks_like_conjugated_sentence("Im heutigen Spiel ist alles ist drin für uns."))
        self.assertTrue(_looks_like_conjugated_sentence("Im heutigen Spiel ist alles drin für uns."))
        self.assertFalse(is_clean_same_sentence_swap(
            "Im heutigen Spiel ist alles drin für uns.",
            "Im heutigen Spiel jede Chance besteht für uns.",
            headword="alles ist drin",
            alt_word="jede Chance besteht",
        ))

        um = normalize_usage_meta({
            "frequency": "daily",
            "context": "street",
            "headword_usage_pct": 92,
            "spoken_note": "تعبير يومي شائع جداً للفرص المفتوحة.",
            "headword_pos": "phrase",
            "quick_example": "Im heutigen Spiel ist alles drin für uns.",
            "quick_example_ar": "في مباراة اليوم كل شيء وارد لنا.",
            "street_mode": "original_is_natural",
            "street_alternative": None,
        }, text="alles ist drin")
        self.assertIsNotNone(um)
        self.assertEqual(um["headword_usage_pct"], 92)
        self.assertTrue(is_usage_meta_valid_v6(um, word="alles ist drin"))

        syns = normalize_synonym_meta_list(
            [{
                "word": "vermuten",
                "meaning_ar": "يفترض",
                "when_short_ar": "توقع منطقي مبني على دليل",
                "pos": "verb",
                "same_pos": True,
                "match_pct": 85,
                "register": "both",
                "fits_main_sentence": True,
                "swapped_example": "Ich vermute, dass er bald kommt.",
                "swapped_example_ar": "أفترض أنه سيأتي قريباً.",
                "diff_ar": "مبني على استنتاج منطقي أكثر من الإحساس.",
            }],
            ["vermuten"],
            headword="ahnen",
            headword_pos="verb",
            quick_example="Ich ahne, dass er bald kommt.",
        )
        self.assertIsNotNone(syns)
        self.assertEqual(syns[0]["when_short_ar"], "توقع منطقي مبني على دليل")
        self.assertTrue(is_synonym_meta_valid(
            syns, ["vermuten"], headword="ahnen", headword_pos="verb", quick_example="Ich ahne, dass er bald kommt."
        ))

        term = f"CoachQuick_{uuid.uuid4().hex[:6]}"
        digest = get_tts_cache_key(term, lang="de", voice="default", rate="1.0")
        tts_file = TTS_CACHE_DIR / f"{digest}.mp3"
        client = TestClient(app)
        try:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = [[["اختبار سريع", term, None, None, 10]], None, "de"]
            mock_client = MagicMock()
            mock_client.get = AsyncMock(return_value=mock_resp)
            with patch("app.fast_media._get_http_client", return_value=mock_client):
                r1 = client.post("/api/translate/quick", json={"text": term})
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.json()["arabic_meaning"], "اختبار سريع")
            self.assertFalse(r1.json()["cached"])

            r2 = client.post("/api/translate/quick", json={"text": term})
            self.assertEqual(r2.status_code, 200)
            self.assertTrue(r2.json()["cached"])

            fake_mp3 = b"ID3\x03\x00\x00\x00\x00\x00\x00" + (b"\xff\xfb\x90\x00" * 40)
            mock_tts_resp = MagicMock()
            mock_tts_resp.status_code = 200
            mock_tts_resp.content = fake_mp3
            mock_tts_client = MagicMock()
            mock_tts_client.get = AsyncMock(return_value=mock_tts_resp)
            with patch("app.fast_media._get_http_client", return_value=mock_tts_client):
                t1 = client.get("/api/tts", params={"text": term, "lang": "de"})
            self.assertEqual(t1.status_code, 200)
            self.assertEqual(t1.headers.get("x-tts-cache"), "MISS")
            self.assertIn("immutable", t1.headers.get("cache-control", ""))

            t2 = client.get("/api/tts", params={"text": term, "lang": "de"})
            self.assertEqual(t2.status_code, 200)
            self.assertEqual(t2.headers.get("x-tts-cache"), "HIT")
        finally:
            conn = get_connection()
            try:
                with conn:
                    conn.execute("DELETE FROM translation_cache WHERE text_lower = ?", (term.lower(),))
            finally:
                conn.close()
            if tts_file.exists():
                tts_file.unlink()

    def test_v43_separable_verb_validator_and_own_example(self):
        """Verifies deterministic separable-verb validator & Schema v3 own_example in German Coach."""
        from pathlib import Path
        from app.gemini_service import _looks_like_conjugated_sentence, has_unsplit_separable_verb_error
        from app.synonym_service import SYNONYM_SCHEMA_VERSION, is_synonym_meta_valid, normalize_synonym_meta_list

        self.assertEqual(SYNONYM_SCHEMA_VERSION, 3)
        self.assertTrue(has_unsplit_separable_verb_error("Die dunklen Wände aufnehmen viel Licht."))
        self.assertFalse(_looks_like_conjugated_sentence("Die dunklen Wände aufnehmen viel Licht."))
        self.assertFalse(has_unsplit_separable_verb_error("Die dunklen Wände nehmen viel Licht auf."))
        self.assertTrue(_looks_like_conjugated_sentence("Die dunklen Wände nehmen viel Licht auf."))

        syns = normalize_synonym_meta_list(
            [
                {
                    "word": "aufnehmen",
                    "meaning_ar": "يمتص",
                    "when_short_ar": "امتصاص الضوء أو المعلومات",
                    "pos": "verb",
                    "same_pos": True,
                    "match_pct": 80,
                    "register": "both",
                    "fits_main_sentence": True,
                    "swapped_example": "Die dunklen Wände nehmen viel Licht auf.",
                    "swapped_example_ar": "الجدران الداكنة تمتص الكثير من الضوء.",
                    "diff_ar": "شائع وأكثر عمومية.",
                },
                {
                    "word": "aufsaugen",
                    "meaning_ar": "يتشرب",
                    "when_short_ar": "امتصاص السوائل كالإسفنجة",
                    "pos": "verb",
                    "same_pos": True,
                    "match_pct": 65,
                    "register": "both",
                    "fits_main_sentence": False,
                    "swapped_example": None,
                    "swapped_example_ar": None,
                    "own_example": "Der Schwamm saugt das Wasser schnell auf.",
                    "own_example_ar": "الإسفنجة تمتص الماء بسرعة.",
                    "diff_ar": "يستخدم للسوائل فقط.",
                },
            ],
            ["aufnehmen", "aufsaugen"],
            headword="absorbieren",
            headword_pos="verb",
            quick_example="Die dunklen Wände absorbieren viel Licht.",
        )
        self.assertIsNotNone(syns)
        self.assertEqual(syns[0]["schema_version"], 3)
        self.assertFalse(syns[1]["fits_main_sentence"])
        self.assertEqual(syns[1]["own_example"], "Der Schwamm saugt das Wasser schnell auf.")
        self.assertTrue(is_synonym_meta_valid(
            syns, ["aufnehmen", "aufsaugen"], headword="absorbieren", headword_pos="verb", quick_example="Die dunklen Wände absorbieren viel Licht."
        ))

        static_dir = Path(__file__).resolve().parent.parent / "app" / "static"
        self.assertIn("⚠️ لسياق تاني", (static_dir / "app.js").read_text(encoding="utf-8"))
        self.assertIn("🔁 تركب هنا", (static_dir / "app.js").read_text(encoding="utf-8"))
        self.assertIn(".syn-own-btn", (static_dir / "styles.css").read_text(encoding="utf-8"))

    def test_503_model_cooldown_skips_unhealthy_model_immediately(self):
        """Verifies 503 UNAVAILABLE puts the failing model on cooldown, falls back to standard Flash, and recovers via jittered retry when all are cooled."""
        from types import SimpleNamespace
        from unittest.mock import patch
        from app.gemini_keys import (
            SERVICE_UNAVAILABLE_ARABIC_MSG,
            clear_cooldowns,
            generate_with_key_rotation,
            get_available_key_model_pairs,
            mark_model_unavailable,
        )
        from app.gemini_service import DEFAULT_CANDIDATE_MODELS, GeminiServiceError

        self.assertEqual(
            DEFAULT_CANDIDATE_MODELS,
            ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-3.6-flash"],
        )

        clear_cooldowns()
        calls = []

        class FakeClient:
            def __init__(self, key):
                self.key = key
                self.models = self

            def generate_content(self, model, contents, config):
                calls.append((self.key, model))
                if model in ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite"):
                    raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")
                return SimpleNamespace(text='{"ok": true}')

        try:
            with patch.dict(os.environ, {"GEMINI_API_KEYS": "keyA_12345678,keyB_12345678", "GEMINI_API_KEY": ""}), \
                 patch("app.gemini_keys.time.sleep", return_value=None):
                txt1, err1 = generate_with_key_rotation(
                    "keyA_12345678",
                    ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash"],
                    lambda k: FakeClient(k),
                    contents="test",
                    config=None,
                )
                self.assertEqual(txt1, '{"ok": true}')
                self.assertIsNone(err1)
                # Both lite models hit 503 on keyA -> keyB skipped on lite -> fell back cleanly to standard gemini-3.5-flash!
                self.assertEqual(
                    calls,
                    [
                        ("keyA_12345678", "gemini-3.5-flash-lite"),
                        ("keyA_12345678", "gemini-3.1-flash-lite"),
                        ("keyA_12345678", "gemini-3.5-flash"),
                    ],
                )
                avail = get_available_key_model_pairs(
                    ["keyA_12345678", "keyB_12345678"],
                    ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash"],
                )
                self.assertTrue(all(m == "gemini-3.5-flash" for _, m in avail))

                # Even if ALL candidate models are simultaneously in cooldown, jittered retry recovers cleanly!
                mark_model_unavailable("gemini-3.5-flash", cooldown_seconds=45.0)
                calls.clear()
                txt2, err2 = generate_with_key_rotation(
                    "keyA_12345678",
                    ["gemini-3.5-flash-lite", "gemini-3.5-flash"],
                    lambda k: FakeClient(k),
                    contents="test2",
                    config=None,
                )
                self.assertEqual(txt2, '{"ok": true}')
                self.assertIsNone(err2)
                self.assertTrue(len(calls) >= 1)

            # Verify /api/correct maps 503 GeminiServiceError cleanly to Arabic message (ZERO raw JSON!)
            client = TestClient(app)
            with patch(
                "app.main.correct_sentence",
                side_effect=GeminiServiceError("All candidate Gemini models failed. Last error: 503 UNAVAILABLE"),
            ):
                err_res = client.post("/api/correct", json={"text": "Unique_503_Error_Probe_Sentence", "level": "B2", "tone": "du", "force_refresh": True})
                self.assertEqual(err_res.status_code, 503)
                detail = err_res.json().get("detail", "")
                self.assertEqual(detail, SERVICE_UNAVAILABLE_ARABIC_MSG)
                self.assertNotIn("503 UNAVAILABLE", detail)
                self.assertNotIn("Gemini API error", detail)
        finally:
            clear_cooldowns()

    def test_two_stage_correction_and_async_details_cache_merge(self):
        """Verifies Stage 1 /api/correct returns fast core correction & Stage 2 /api/correct/details merges radar_rules + examples into cache."""
        import json
        import time
        from unittest.mock import patch
        client = TestClient(app)
        sample = f"Ich spreche mit mein Chef {int(time.time())}."

        stage1_json = json.dumps({
            "is_correct": False,
            "direct_correction": "Ich spreche mit meinem Chef.",
            "native_version": "Ich unterhalte mich gerade mit meinem Chef.",
            "direct_arabic_meaning": "أتحدث مع مديري.",
            "native_arabic_meaning": "أتحدث حالياً مع مديري.",
            "summary_ar": "تصحيح حالة الداتيف بعد mit.",
            "errors": [
                {
                    "wrong": "mit mein Chef",
                    "correct": "mit meinem Chef",
                    "type": "grammar",
                    "arabic_trap": False,
                    "rule_tag": "حرف الجر mit + Dativ",
                    "reason_ar": "بعد mit نستخدم Dativ لذلك mein تصبح meinem.",
                }
            ],
        })
        stage2_json = json.dumps({
            "radar_rules": [
                {
                    "segment": "mit meinem Chef",
                    "level": "B2",
                    "rule_name": "Präposition mit + Dativ",
                    "explanation": "يأتي الاسم المذكر بعد mit مجروراً بـ meinem.",
                    "example_de": "Ich gehe mit meinem Bruder.",
                    "example_ar": "أذهب مع أخي.",
                }
            ],
            "contextual_examples": ["Ich habe mit meinem Chef telefoniert."],
        })

        with patch("app.gemini_service._call_gemini_json", side_effect=[stage1_json, stage2_json]):
            r1 = client.post("/api/correct", json={"text": sample, "level": "B2", "tone": "du"})
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()
            self.assertFalse(d1["is_correct"])
            self.assertTrue(d1["details_pending"])
            self.assertFalse(d1["details_loaded"])
            self.assertEqual(d1["direct_correction"], "Ich spreche mit meinem Chef.")
            self.assertEqual(d1["errors"][0]["wrong"], "mit mein Chef")
            self.assertEqual(d1["errors"][0]["original"], "mit mein Chef")
            self.assertEqual(d1["errors"][0]["correction"], "mit meinem Chef")

            r2 = client.post("/api/correct/details", json={
                "original_text": sample,
                "direct_correction": d1["direct_correction"],
                "level": "B2",
                "tone": "du",
                "correction_id": d1["id"],
            })
            self.assertEqual(r2.status_code, 200)
            d2 = r2.json()
            self.assertEqual(len(d2["radar_rules"]), 1)
            self.assertEqual(d2["radar_rules"][0]["rule_name"], "Präposition mit + Dativ")
            self.assertEqual(d2["contextual_examples"], ["Ich habe mit meinem Chef telefoniert."])

        # Subsequent repeat /api/correct returns cached combined Stage 1 + Stage 2 with zero Gemini calls
        with patch("app.gemini_service._call_gemini_json", side_effect=AssertionError("Cache should satisfy!")):
            r3 = client.post("/api/correct", json={"text": sample, "level": "B2", "tone": "du"})
            self.assertEqual(r3.status_code, 200)
            d3 = r3.json()
            self.assertTrue(d3["cached"])
            self.assertTrue(d3["details_loaded"])
            self.assertEqual(len(d3["radar_rules"]), 1)


    def test_fast_stream_sse_and_cache(self):
        """Verifies /api/correct/fast-stream streams SSE chunks, parses CORRECT/AR/WORDS, and caches hits."""
        import json
        import time
        from unittest.mock import patch
        from app.gemini_service import parse_fast_stream_text

        parsed = parse_fast_stream_text(
            'CORRECT: Ich habe mit meinem Chef gesprochen.\nAR: تحدثت مع مديري.\nWORDS: der Chef = المدير | sprechen = يتحدث'
        )
        self.assertEqual(parsed["correct"], "Ich habe mit meinem Chef gesprochen.")
        self.assertEqual(parsed["ar"], "تحدثت مع مديري.")
        self.assertEqual(len(parsed["words"]), 2)
        self.assertEqual(parsed["words"][0]["word"], "der Chef")

        sample = f"die meistert was bedeutet gemeistert {int(time.time())}"
        fake_chunks = [
            {"delta": "CORRECT: Gemeistert bedeutet erfolgreich bewältigt.\n", "model": "gemini-3.5-flash-lite", "provider": "gemini"},
            {"delta": "AR: تعني أتقن أو تغلّب على بنجاح.\nWORDS: meistern = يتقن | gemeistert = مُتقَن / متغلَّب عليه", "model": "gemini-3.5-flash-lite", "provider": "gemini"},
        ]

        client = TestClient(app)
        with patch("app.main.iter_fast_correction_chunks", return_value=iter(fake_chunks)):
            res = client.post("/api/correct/fast-stream", json={"text": sample, "level": "B2", "tone": "du"})
            self.assertEqual(res.status_code, 200)
            self.assertIn("text/event-stream", res.headers["content-type"])
            events = [
                json.loads(ln[5:].strip())
                for ln in res.text.splitlines()
                if ln.strip().startswith("data:")
            ]
            done_ev = next(e for e in events if e.get("type") == "done")
            self.assertFalse(done_ev["cached"])
            self.assertIn("Gemeistert", done_ev["correct"])
            self.assertGreaterEqual(len(done_ev["words"]), 2)

        # Repeat request hits SQLite fast cache with zero LLM stream calls
        with patch("app.main.iter_fast_correction_chunks", side_effect=AssertionError("Should use fast cache")):
            res2 = client.post("/api/correct/fast-stream", json={"text": sample, "level": "B2", "tone": "du"})
            self.assertEqual(res2.status_code, 200)
            events2 = [
                json.loads(ln[5:].strip())
                for ln in res2.text.splitlines()
                if ln.strip().startswith("data:")
            ]
            self.assertTrue(events2[-1]["cached"])
            self.assertIn("Gemeistert", events2[-1]["correct"])

    def test_mymemory_chunking_warning_rejection_direct_translate_and_whisper(self):
        """Verifies >500-byte UTF-8 MyMemory chunking, warning guard, direct DE<->AR cache, /api/config, and Whisper STT."""
        import json
        import time
        from unittest.mock import patch
        from app.fast_media import split_text_utf8_chunks, _decode_and_validate_mymemory, _is_suspicious_short_translation
        from app.db import get_connection

        # 1. Verify multi-byte Arabic paragraph (>500 UTF-8 bytes) splits cleanly <=420 bytes each
        long_ar = (
            "أريد أن أتدرب يومياً على المحادثة باللغة الألمانية في العمل ومع الزملاء، "
            "لكي أتمكن من التعبير عن أفكاري بوضوح وثقة كاملة أثناء الاجتماعات والمقابلات المهمة! "
            "كما أحتاج إلى تعلم المفردات والتعبيرات اليومية الشائعة بشكل منظم ومستمر، "
            "وعندما أسمع جملاً جديدة في الأخبار أو البودكاست أحفظها مباشرة في الحافظة الذكية لمراجعتها دائماً."
        )
        self.assertGreater(len(long_ar.encode("utf-8")), 500)
        chunks = split_text_utf8_chunks(long_ar, max_bytes=420)
        self.assertGreaterEqual(len(chunks), 2)
        for ch in chunks:
            self.assertLessEqual(len(ch.encode("utf-8")), 420)

        # 2. Verify MyMemory quota/warning messages and HTML entities are handled properly
        self.assertEqual(
            _decode_and_validate_mymemory({
                "responseStatus": 429,
                "responseData": {"translatedText": "MYMEMORY WARNING: YOU USED ALL AVAILABLE FREE TRANSLATIONS"},
            }),
            "",
        )
        self.assertEqual(
            _decode_and_validate_mymemory({
                "responseStatus": 200,
                "responseData": {"translatedText": "It&#39;s &amp; clear"},
            }),
            "It's & clear",
        )

        # 3. Verify Layer 2 (Google gtx primary), Layer 4 (MyMemory fallback), and short-word bloated TM rejection
        self.assertTrue(_is_suspicious_short_translation("Vorwarnung", "فقط نصيحه اذا لم يكن هناك زواج"))
        self.assertFalse(_is_suspicious_short_translation("Vorwarnung", "تحذير مسبق"))

        ts = int(time.time() * 1000)
        sample_ar = f"أريد التدرب على المحادثة {ts}"
        called_emails = []

        class _FakeResp:
            def __init__(self, status_code, payload):
                self.status_code = status_code
                self._payload = payload
            def json(self):
                return self._payload

        class _FakeGtxClient:
            async def get(self, url, params=None, timeout=4.0):
                if "translate.googleapis.com" in url:
                    return _FakeResp(200, [[["إنذار مسبق", "Vorwarnung"]]])
                raise AssertionError(f"Unexpected fallback call when gtx succeeded: {url}")

        class _FakeClient:
            async def get(self, url, params=None, timeout=4.0):
                if "api.mymemory.translated.net" in url:
                    called_emails.append((url, (params or {}).get("de"), (params or {}).get("langpair")))
                    if params and params.get("q") == f"Vorwarnung_{ts}":
                        return _FakeResp(200, {"responseStatus": 200, "responseData": {"translatedText": "فقط نصيحه اذا لم يكن هناك زواج"}})
                    return _FakeResp(200, {"responseStatus": 200, "responseData": {"translatedText": f"Ich möchte Konversation üben {ts}"}})
                return _FakeResp(503, {})

        client = TestClient(app)
        sample_de = f"Vorwarnung_{ts}"
        try:
            with patch("app.gemini_service._call_gemini_json", side_effect=AssertionError("Must not call Gemini")):
                with patch("app.fast_media._get_http_client", return_value=_FakeGtxClient()):
                    rg = client.post("/api/translate/direct", json={"text": sample_de, "source": "de", "target": "ar"})
                    self.assertEqual(rg.status_code, 200)
                    self.assertEqual(rg.json()["source"], "google_translate")
                    self.assertEqual(rg.json()["translated_text"], "إنذار مسبق")

                conn = get_connection()
                with conn:
                    conn.execute("DELETE FROM translation_cache WHERE text_lower = ?", (sample_de.lower(),))
                conn.close()

                with patch("app.fast_media._get_http_client", return_value=_FakeClient()):
                    with patch("app.config.MYMEMORY_EMAIL", "fifasteam5611@gmail.com"):
                        r_bad_tm = client.post("/api/translate/direct", json={"text": sample_de, "source": "de", "target": "ar"})
                        self.assertEqual(r_bad_tm.status_code, 200)
                        self.assertEqual(r_bad_tm.json()["translated_text"], "")
                        self.assertEqual(r_bad_tm.json()["source"], "unavailable")

                        r1 = client.post("/api/translate/direct", json={"text": sample_ar, "source": "ar", "target": "de"})
                        self.assertEqual(r1.status_code, 200)
                        d1 = r1.json()
                        self.assertFalse(d1["cached"])
                        self.assertEqual(d1["source"], "mymemory")
                        self.assertIn("Ich möchte", d1["translated_text"])
                        self.assertTrue(any(c[1] == "fifasteam5611@gmail.com" and c[2] == "ar|de" for c in called_emails))

            # Repeat hit must come from SQLite cache (HTTP client never even called)
            r2 = client.post("/api/translate/direct", json={"text": sample_ar, "source": "ar", "target": "de"})
            self.assertEqual(r2.status_code, 200)
            self.assertTrue(r2.json()["cached"])
            self.assertEqual(r2.json()["source"], "sqlite_cache")

            # Identical source == target returns 400
            r_bad = client.post("/api/translate/direct", json={"text": "Hallo", "source": "de", "target": "de"})
            self.assertEqual(r_bad.status_code, 400)
        finally:
            conn = get_connection()
            with conn:
                conn.execute("DELETE FROM translation_cache WHERE text_lower = ?", (f"ar>de:{sample_ar.lower()}",))
            conn.close()

        # 4. Verify /api/config exposes safe boolean without leaking secrets
        cfg_res = client.get("/api/config")
        self.assertEqual(cfg_res.status_code, 200)
        cfg_json = cfg_res.json()
        self.assertIn("groq_whisper_enabled", cfg_json)
        self.assertNotIn("gsk_", json.dumps(cfg_json))

        # 5. Verify POST /api/stt/whisper handles tiny/empty audio & valid audio cleanly
        with patch("app.main.GROQ_API_KEY", "gsk_test_masked"), patch("app.config.GROQ_API_KEY", "gsk_test_masked"):
            r_empty = client.post(
                "/api/stt/whisper",
                files={"file": ("tiny.webm", b"tiny", "audio/webm")},
                data={"language": "de"},
            )
            self.assertEqual(r_empty.status_code, 200)
            self.assertTrue(r_empty.json().get("empty"))

            class _FakeWhisperClient:
                async def post(self, url, headers=None, data=None, files=None, timeout=12.0):
                    return _FakeResp(200, {
                        "text": "Guten Tag mein Freund.",
                        "segments": [{"no_speech_prob": 0.01}],
                    })

            with patch("app.fast_media._get_http_client", return_value=_FakeWhisperClient()):
                r_ok = client.post(
                    "/api/stt/whisper",
                    files={"file": ("voice.webm", b"0" * 1024, "audio/webm")},
                    data={"language": "de-DE"},
                )
                self.assertEqual(r_ok.status_code, 200)
                w_data = r_ok.json()
                self.assertEqual(w_data["text"], "Guten Tag mein Freund.")
                self.assertEqual(w_data["engine"], "groq-whisper")

    def test_fast_stream_uses_groq_and_falls_back_to_gemini(self):
        """Verifies FAST_LLM uses qwen/qwen3.8-27b via Groq key, falls back to Gemini on error/429, and /api/correct emits model telemetry."""
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        import app.config as cfg
        import app.gemini_service as gs

        self.assertEqual(cfg.FAST_LLM_MODEL, "qwen/qwen3.8-27b")
        if cfg.GROQ_API_KEY and "groq.com" in cfg.FAST_LLM_BASE_URL.lower():
            self.assertTrue(bool(cfg.FAST_LLM_API_KEY))

        # 1. Groq primary fast stream
        groq_chunks = [{"delta": "CORRECT: Hallo Welt.\nAR: مرحبا بالعالم.\nWORDS: Welt = العالم", "model": "qwen/qwen3.8-27b", "provider": "fast_llm"}]
        with patch.object(gs, "FAST_LLM_API_KEY", "gsk_test"), patch.object(gs, "_iter_openai_compat_fast_stream", return_value=iter(groq_chunks)):
            out = list(gs.iter_fast_correction_chunks("Hallo Welt", level="B2", tone="du"))
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0]["provider"], "fast_llm")
            self.assertEqual(out[0]["model"], "qwen/qwen3.8-27b")

        # 2. Automatic Gemini streaming fallback when Groq fails with 429
        def _failing_groq(_prompt):
            raise RuntimeError("FAST_LLM upstream HTTP 429")
            yield {}

        class _FakeGeminiClient:
            class _Models:
                def generate_content_stream(self, **kwargs):
                    return iter([SimpleNamespace(text="CORRECT: Guten Tag.\nAR: نهارك سعيد.\nWORDS: Tag = يوم")])
            models = _Models()

        with patch.object(gs, "FAST_LLM_API_KEY", "gsk_test"), \
             patch.object(gs, "_iter_openai_compat_fast_stream", side_effect=_failing_groq), \
             patch.object(gs, "GEMINI_API_KEY", "AIzaDummyFallbackKey"), \
             patch.object(gs, "parse_configured_keys", return_value=["AIzaDummyFallbackKey"]), \
             patch.object(gs, "_get_client", return_value=_FakeGeminiClient()):
            fb_out = list(gs.iter_fast_correction_chunks("Guten Tag", level="B2", tone="du"))
            self.assertGreaterEqual(len(fb_out), 1)
            self.assertEqual(fb_out[0]["provider"], "gemini")

        # 3. Verify POST /api/correct includes model telemetry
        try:
            gs.set_last_used_model("gemini-3.5-flash-lite")
            sample = f"Ich habe ein Testbuch {int(__import__('time').time() * 1000)}."
            fake_json = json.dumps({
                "is_correct": True,
                "direct_correction": sample,
                "native_version": sample,
                "direct_arabic_meaning": "لدي كتاب اختبار.",
                "native_arabic_meaning": "لدي كتاب اختبار.",
                "summary_ar": "الجملة سليمة.",
                "errors": [],
            })
            client = TestClient(app)
            with patch("app.gemini_service._call_gemini_json", return_value=fake_json), \
                 patch("app.gemini_service.get_last_used_model", return_value="gemini-3.5-flash-lite"):
                res = client.post("/api/correct", json={"text": sample, "level": "B2", "tone": "du"})
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.json().get("model"), "gemini-3.5-flash-lite")
        finally:
            from app.gemini_keys import clear_cooldowns
            clear_cooldowns()

    def test_contextual_word_translation_cache_fallback_and_clip(self):
        from unittest.mock import AsyncMock, patch
        from app import fast_media as fm
        from app.db import context_translation_cache_key, get_connection, delete_clip

        init_db()
        ctx_sent = "du nicht ein bloßer Verdacht in unserem Team bist"
        ck, _, _ = context_translation_cache_key("bloßer", ctx_sent)
        conn = get_connection()
        try:
            with conn:
                conn.execute("DELETE FROM context_word_translations WHERE cache_key = ?", (ck,))
        finally:
            conn.close()

        client = TestClient(app)
        groq_mock = AsyncMock(
            return_value={
                "context_meaning_ar": "مجرد",
                "other_meanings_ar": "عارٍ • مكشوف",
                "lemma": "bloß",
            }
        )
        # Ensure Gemini is NEVER touched even on failure/fallback
        gemini_guard = patch("app.gemini_service._call_gemini_json", side_effect=AssertionError("Gemini must never run"))
        with gemini_guard, patch.object(fm, "_call_groq_context_meaning", groq_mock):
            r1 = client.post(
                "/api/translate/quick",
                json={"text": "bloßer", "context_sentence": ctx_sent},
            )
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()
            self.assertEqual(d1["context_meaning_ar"], "مجرد")
            self.assertEqual(d1["other_meanings_ar"], "عارٍ • مكشوف")
            self.assertEqual(d1["lemma"], "bloß")
            self.assertTrue(d1["is_contextual"])
            self.assertEqual(d1["provider"], "groq")
            self.assertFalse(d1["cached"])
            self.assertEqual(groq_mock.await_count, 1)

            # Second identical (word + sentence_hash) lookup hits SQLite in 0 Groq calls
            r2 = client.post(
                "/api/translate/quick",
                json={"text": "bloßer", "context_sentence": ctx_sent},
            )
            self.assertEqual(r2.status_code, 200)
            d2 = r2.json()
            self.assertTrue(d2["cached"])
            self.assertEqual(d2["context_meaning_ar"], "مجرد")
            self.assertEqual(groq_mock.await_count, 1)

            # Save to clipboard using contextual meaning (ZERO Gemini)
            clip_res = client.post(
                "/api/clips",
                json={"text": "bloßer_test_ctx", "arabic_meaning": d2["context_meaning_ar"], "is_special": False},
            )
            self.assertIn(clip_res.status_code, (200, 201))
            self.assertEqual(clip_res.json()["arabic_meaning"], "مجرد")
            delete_clip(clip_res.json()["id"])

        # Fallback test when Groq fails/times out (returns None): falls back cleanly without Gemini
        other_sent = "Mit bloßer Hand konnte er den Stein kaum heben."
        ck2, _, _ = context_translation_cache_key("bloßer", other_sent)
        conn2 = get_connection()
        try:
            with conn2:
                conn2.execute("DELETE FROM context_word_translations WHERE cache_key = ?", (ck2,))
        finally:
            conn2.close()

        class _FakeResp:
            status_code = 200
            def json(self):
                return [[["مجرد / عارٍ", "bloßer", None, None]]]

        fake_client = AsyncMock()
        fake_client.get = AsyncMock(return_value=_FakeResp())
        with gemini_guard, \
             patch.object(fm, "_call_groq_context_meaning", AsyncMock(return_value=None)), \
             patch.object(fm, "get_cached_translation", return_value=""), \
             patch.object(fm, "_get_http_client", return_value=fake_client):
            rf = client.post(
                "/api/translate/quick",
                json={"text": "bloßer", "context_sentence": other_sent},
            )
            self.assertEqual(rf.status_code, 200)
            df = rf.json()
            self.assertFalse(df["is_contextual"])
            self.assertEqual(df["provider"], "fallback")
            self.assertTrue(bool(df["context_meaning_ar"]))

        # Verify popup UI context markers in german_coach app.js & index.html
        js_src = client.get("/static/app.js").text
        html_src = client.get("/").text
        for tok in ("sel-ctx-badge", "sel-other-meanings", "context_sentence", "في السياق", "جاري الترجمة بالسياق"):
            self.assertTrue((tok in js_src) or (tok in html_src))

    def test_create_clip_skips_ai_when_arabic_meaning_supplied(self):
        """POST /api/clips must NOT invoke blocking Gemini/AI enrichment when arabic_meaning is supplied or cached."""
        import time
        from unittest.mock import patch

        client = TestClient(app)
        clear_clips()

        with patch("app.main.explain_clip", side_effect=AssertionError("explain_clip should not run!")), \
             patch("app.main.analyze_usage_batch", side_effect=AssertionError("analyze_usage_batch should not run!")), \
             patch("app.main.analyze_prepositions_batch", side_effect=AssertionError("analyze_prepositions_batch should not run!")), \
             patch("app.main.analyze_synonyms_batch", side_effect=AssertionError("analyze_synonyms_batch should not run!")):
            t0 = time.perf_counter()
            r1 = client.post(
                "/api/clips",
                json={
                    "text": "Verantwortung",
                    "arabic_meaning": "المسؤولية",
                    "label": "القراءة: Test",
                    "is_special": False,
                },
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.json()["arabic_meaning"], "المسؤولية")
            self.assertLess(elapsed_ms, 250.0)

            r2 = client.post(
                "/api/clips",
                json={
                    "text": "sich freuen",
                    "arabic_meaning": "يفرح",
                    "label": "القراءة: Test",
                    "is_special": True,
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertTrue(r2.json()["is_special"])
            # Offline known-preposition lookup still populates cleanly without AI
            self.assertIsNotNone(r2.json()["preposition_meta"])

            # Cached single-word lookup when arabic_meaning omitted must also skip extra batch AI calls
            set_cached_word("Geduld", "die Geduld", "الصبر", [])
            r3 = client.post("/api/clips", json={"text": "Geduld"})
            self.assertEqual(r3.status_code, 200)
            self.assertEqual(r3.json()["arabic_meaning"], "الصبر")

    def test_clip_lemma_normalization_and_rich_synonym_enrichment(self):
        """
        Verifies:
        1) Local 0ms lemma normalization on POST /api/clips (kuschelt->kuscheln, zarter->zart,
           Blätter->das Blatt, ging->gehen, schlägt ... aus->ausschlagen, Eltern->die Eltern,
           while aus Versehen & in Verbindung bringen stay intact).
        2) Non-blocking BackgroundTasks Groq lemma refinement for unknown inflected saves (ZERO Gemini).
        3) POST /api/clips/{id}/enrich-rich normalizes inflected headword + fixes broken examples +
           ALWAYS populates 2-3 synonyms + A1-C1 extra_examples + merges duplicate collisions safely.
        4) POST /api/clips/normalize-check inspects locally with ZERO AI calls.
        """
        import time
        from unittest.mock import patch

        client = TestClient(app)
        clear_clips()

        gemini_guard = patch(
            "app.gemini_service._call_gemini_json",
            side_effect=AssertionError("Gemini must NEVER run during clip normalization or enrich-rich!"),
        )
        explain_guard = patch(
            "app.main.explain_clip",
            side_effect=AssertionError("explain_clip must NEVER run!"),
        )

        # 1. Fast 0ms deterministic local lemma normalization on POST /api/clips
        with gemini_guard, explain_guard, patch(
            "app.clip_lemma_service._post_groq_json",
            side_effect=AssertionError("Local known forms must NOT call Groq!"),
        ):
            t0 = time.perf_counter()
            r_verb = client.post("/api/clips", json={"text": "kuschelt", "arabic_meaning": "يتحاضن"})
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(r_verb.status_code, 200)
            self.assertLess(elapsed_ms, 250.0)
            self.assertEqual(r_verb.json()["text"], "kuscheln")
            self.assertEqual(r_verb.json()["surface_form"], "kuschelt")

            r_adj = client.post("/api/clips", json={"text": "zarter", "arabic_meaning": "أرقّ"})
            self.assertEqual(r_adj.status_code, 200)
            self.assertEqual(r_adj.json()["text"], "zart")
            self.assertEqual(r_adj.json()["surface_form"], "zarter")
            self.assertIn("رقيق", r_adj.json()["arabic_meaning"])

            r_noun = client.post("/api/clips", json={"text": "Blätter", "arabic_meaning": "أوراق الأشجار"})
            self.assertEqual(r_noun.status_code, 200)
            self.assertEqual(r_noun.json()["text"], "das Blatt")
            self.assertEqual(r_noun.json()["surface_form"], "Blätter")

            r_sep = client.post("/api/clips", json={"text": "schlägt ... aus", "arabic_meaning": "يرفض / ينبت"})
            self.assertEqual(r_sep.status_code, 200)
            self.assertEqual(r_sep.json()["text"], "ausschlagen")

            r_past = client.post("/api/clips", json={"text": "ging", "arabic_meaning": "ذهب"})
            self.assertEqual(r_past.status_code, 200)
            self.assertEqual(r_past.json()["text"], "gehen")

            r_cmp = client.post("/api/clips", json={"text": "höher", "arabic_meaning": "أعلى"})
            self.assertEqual(r_cmp.status_code, 200)
            self.assertEqual(r_cmp.json()["text"], "hoch")

            r_pl_only = client.post("/api/clips", json={"text": "Eltern", "arabic_meaning": "الوالدان"})
            self.assertEqual(r_pl_only.status_code, 200)
            self.assertEqual(r_pl_only.json()["text"], "die Eltern")

            r_idiom1 = client.post("/api/clips", json={"text": "aus Versehen", "arabic_meaning": "عن طريق الخطأ"})
            self.assertEqual(r_idiom1.status_code, 200)
            self.assertEqual(r_idiom1.json()["text"], "aus Versehen")

            r_idiom2 = client.post("/api/clips", json={"text": "in Verbindung bringen", "arabic_meaning": "يربط بـ"})
            self.assertEqual(r_idiom2.status_code, 200)
            self.assertEqual(r_idiom2.json()["text"], "in Verbindung bringen")

            # Reader explicit resolved_word handoff
            r_res = client.post("/api/clips", json={
                "text": "klicken",
                "resolved_word": "an|klicken",
                "surface_form": "klicken",
                "arabic_meaning": "ينقر على",
            })
            self.assertEqual(r_res.status_code, 200)
            self.assertEqual(r_res.json()["text"], "anklicken")
            self.assertEqual(r_res.json()["surface_form"], "klicken")

        # 2. Unknown inflected save triggers non-blocking BackgroundTasks Groq lemma normalization
        with gemini_guard, explain_guard, patch(
            "app.main.resolve_groq_api_key",
            return_value="gsk_test_mock",
        ), patch(
            "app.clip_lemma_service.resolve_groq_api_key",
            return_value="gsk_test_mock",
        ), patch(
            "app.clip_lemma_service._post_groq_json",
            return_value={"base_word": "verlangen", "base_arabic": "يطلب / يطالب بـ", "changed": True},
        ):
            r_bg = client.post("/api/clips", json={"text": "verlangte", "arabic_meaning": "طالب بـ"})
            self.assertEqual(r_bg.status_code, 200)
            updated_bg = get_clip_by_id(r_bg.json()["id"])
            self.assertIsNotNone(updated_bg)
            self.assertEqual(updated_bg["text"], "verlangen")
            self.assertEqual(updated_bg["surface_form"], "verlangte")

        # 3. Existing #21 zarter clip (has quick_example, ZERO synonyms) MUST NOT be skipped when force=False
        clear_clips()
        zarter_clip = save_clip(
            text="zarter",
            arabic_meaning="أرقّ",
            label="القراءة: projekt b2 neu testbuch",
            usage_meta={
                "usage_schema_version": 7,
                "frequency": "medium",
                "context": "work",
                "headword_usage_pct": 75,
                "spoken_note": "تستخدم لوصف الطعام أو المشاعر.",
                "quick_example": "Das Fleisch ist heute besonders zarter und saftig.",
                "quick_example_ar": "اللحم اليوم طري جداً وشهي.",
                "headword_pos": "adjective",
                "street_mode": "original_is_natural",
            },
        )
        self.assertFalse(zarter_clip["has_synonyms"])
        self.assertTrue(zarter_clip["looks_inflected"])
        self.assertTrue(zarter_clip["needs_enrichment"])

        # Fast local inspector (ZERO AI calls)
        with gemini_guard, patch(
            "app.clip_lemma_service._post_groq_json",
            side_effect=AssertionError("normalize-check must NOT call Groq!"),
        ):
            r_chk = client.post("/api/clips/normalize-check")
            self.assertEqual(r_chk.status_code, 200)
            chk_data = r_chk.json()
            self.assertEqual(chk_data["missing_synonyms_count"], 1)
            self.assertEqual(chk_data["needs_normalize_count"], 1)
            self.assertEqual(chk_data["items"][0]["suggested_base"], "zart")

        mock_rich_groq = {
            "base_word": "zart",
            "base_arabic": "رقيق / طري",
            "pos": "adjective",
            "grammar_note": "Komparativ: zarter, Superlativ: am zartesten",
            "example_de": "Das Fleisch ist heute besonders zart und saftig.",
            "example_ar": "اللحم اليوم طري جداً وشهي.",
            "synonyms": [
                {
                    "word": "weich",
                    "arabic": "ناعم / طري",
                    "nuance_ar": "يصف الملمس اللين عموماً للطعام والأقمشة",
                    "similarity_pct": 85,
                    "fit": "fits_here",
                    "register": "شارع وعمل",
                    "swapped_example": "Das Fleisch ist heute besonders weich und saftig.",
                    "swapped_example_ar": "اللحم اليوم ناعم جداً وشهي.",
                    "own_example": "Das Kissen ist sehr weich.",
                    "own_example_ar": "الوسادة ناعمة جداً.",
                },
                {
                    "word": "sanft",
                    "arabic": "لطيف / رقيق",
                    "nuance_ar": "يُستخدم أكثر للمشاعر والصوت واللمس",
                    "similarity_pct": 72,
                    "fit": "other_context",
                    "register": "شارع وعمل",
                    "swapped_example": None,
                    "swapped_example_ar": None,
                    "own_example": "Sie hat eine sanfte Stimme.",
                    "own_example_ar": "لديها صوت رقيق ولطيف.",
                },
            ],
            "usage_meta": {
                "frequency": "daily",
                "context": "street",
                "headword_usage_pct": 84,
                "spoken_note": "تُستخدم لوصف اللحم الطري والملمس الرقيق",
                "street_mode": "original_is_natural",
            },
            "preposition_meta": {
                "has_preposition": False,
                "is_reflexive": False,
                "usage_mode": "direct_only",
                "items": [],
                "pattern_tip_ar": None,
            },
            "extra_examples": [
                {"level": "A1", "de": "Das Brot ist zart.", "ar": "الخبز طري."},
                {"level": "A2", "de": "Das Gemüse bleibt schön zart.", "ar": "تبقى الخضروات طرية وجميلة."},
                {"level": "B1", "de": "Wir kochen das Fleisch, bis es zart wird.", "ar": "نطبخ اللحم حتى يصبح طرياً."},
                {"level": "B2", "de": "Die zarte Pflanze braucht viel Licht.", "ar": "النبتة الرقيقة تحتاج للكثير من الضوء."},
                {"level": "C1", "de": "Ein zarter Hinweis reichte völlig aus.", "ar": "إشارة لطيفة كانت كافية تماماً."},
            ],
        }

        with gemini_guard, patch(
            "app.clip_lemma_service.resolve_groq_api_key",
            return_value="gsk_test_mock",
        ), patch(
            "app.clip_lemma_service._post_groq_json",
            return_value=mock_rich_groq,
        ) as mock_groq:
            r_enrich = client.post(f"/api/clips/{zarter_clip['id']}/enrich-rich", json={"force": False})
            self.assertEqual(r_enrich.status_code, 200)
            self.assertEqual(mock_groq.call_count, 1)
            ed = r_enrich.json()
            self.assertEqual(ed["text"], "zart")
            self.assertEqual(ed["arabic_meaning"], "رقيق / طري")
            self.assertEqual(ed["surface_form"], "zarter")
            self.assertEqual(ed["usage_meta"]["quick_example"], "Das Fleisch ist heute besonders zart und saftig.")
            self.assertEqual(ed["synonyms"], ["weich", "sanft"])
            self.assertTrue(ed["has_synonyms"])
            self.assertFalse(ed["looks_inflected"])
            self.assertFalse(ed["needs_enrichment"])
            self.assertIsNotNone(ed["synonym_meta"])
            self.assertEqual(len(ed["rich_card"]["extra_examples"]), 5)

            # Second call with force=False hits cache in 0 Groq calls
            r_cached = client.post(f"/api/clips/{ed['id']}/enrich-rich", json={"force": False})
            self.assertEqual(r_cached.status_code, 200)
            self.assertTrue(r_cached.json()["cached"])
            self.assertEqual(mock_groq.call_count, 1)

        # 4. Duplicate-lemma collision safety: merging "zarter" (special=False) into existing "zart" (special=True)
        clear_clips()
        existing_base = save_clip(text="zart", arabic_meaning="رقيق", is_special=True)
        dup_inflected = save_clip(text="zarten", arabic_meaning="رقيق", is_special=False)
        with gemini_guard, patch(
            "app.clip_lemma_service.resolve_groq_api_key",
            return_value="gsk_test_mock",
        ), patch(
            "app.clip_lemma_service._post_groq_json",
            return_value=mock_rich_groq,
        ):
            r_merge = client.post(f"/api/clips/{dup_inflected['id']}/enrich-rich", json={"force": True})
            self.assertEqual(r_merge.status_code, 200)
            md = r_merge.json()
            self.assertEqual(md["id"], existing_base["id"])
            self.assertEqual(md["deleted_duplicate_id"], dup_inflected["id"])
            self.assertTrue(md["is_special"])
            self.assertEqual(len(get_clips()), 1)

    def test_auto_enrich_queue_for_new_clips_and_prepositional_verb_preservation(self):
        """
        Verifies:
        1) Pre-existing old clips in SQLite are NEVER auto-enriched on server startup.
        2) POST /api/clips responds fast (< 200ms) with ZERO blocking AI calls, enqueues ONLY the new clip,
           passes context_sentence, and the sequential worker upgrades it to enrich_status='ready'.
        3) Graceful 429 handling backs off cleanly and leaves clip marked needs_enrichment=True ('pending').
        4) Prepositional verbs ('leiden an' + '+ D' from 'woran') are preserved intact (never stripped to
           'leiden' and never reverted to 'woran'), and deduplicated safely.
        """
        import time
        from unittest.mock import patch
        import app.main as coach_main
        from app.db import save_clip

        clear_clips()
        # 1. Seed pre-existing incomplete old clip BEFORE server lifespan startup
        old_clip = save_clip(text="Bestandteil", arabic_meaning="مكوّن / جزء")
        self.assertTrue(old_clip["needs_enrichment"])

        groq_calls = []
        mock_prep_groq = {
            "base_word": "leiden",  # Deliberately try stripping prep to test Python guardrail!
            "base_arabic": "يعاني من (مرض/مشكلة)",
            "pos": "verb",
            "grammar_note": "Perfekt: hat gelitten",
            "example_de": "Viele Menschen leiden an dieser Krankheit.",
            "example_ar": "كثير من الناس يعانون من هذا المرض.",
            "synonyms": [
                {
                    "word": "erkranken an",
                    "arabic": "يُصاب بـ",
                    "nuance_ar": "تُستخدم لبداية الإصابة بالمرض",
                    "similarity_pct": 85,
                    "fit": "other_context",
                    "register": "شارع وعمل",
                    "swapped_example": None,
                    "swapped_example_ar": None,
                    "own_example": "Er ist an Grippe erkrankt.",
                    "own_example_ar": "أُصيب بالإنفلونزا.",
                },
                {
                    "word": "betroffen sein von",
                    "arabic": "يتأثر بـ",
                    "nuance_ar": "أعم في السياق الرسمي والطبي",
                    "similarity_pct": 78,
                    "fit": "other_context",
                    "register": "عمل",
                    "swapped_example": None,
                    "swapped_example_ar": None,
                    "own_example": "Viele sind von dieser Allergie betroffen.",
                    "own_example_ar": "كثيرون متأثرون بهذه الحساسية.",
                },
            ],
            "usage_meta": {
                "frequency": "daily",
                "context": "street",
                "headword_usage_pct": 88,
                "spoken_note": "يُستخدم للأمراض المزمنة والأعراض الصحية.",
                "street_mode": "original_is_natural",
            },
            "preposition_meta": {
                "has_preposition": True,
                "is_reflexive": False,
                "usage_mode": "required_prep",
                "items": [
                    {
                        "preposition": "an",
                        "case": "Dativ",
                        "case_short": "+D",
                        "strength": "required",
                        "formula": "leiden an (+D)",
                        "when_ar": "المعاناة من مرض",
                        "mini_example": "Er leidet an Diabetes.",
                        "mini_example_ar": "يعاني من السكري.",
                        "pattern_key": "participation_an",
                    }
                ],
                "pattern_tip_ar": "💡 للأمراض يأخذ (an + D).",
            },
            "extra_examples": [
                {"level": "A1", "de": "Er leidet an Schmerzen.", "ar": "يعاني من آلام."},
                {"level": "A2", "de": "Meine Oma leidet an Rheuma.", "ar": "جدتي تعاني من الروماتيزم."},
                {"level": "B1", "de": "Viele leiden an Allergien.", "ar": "كثيرون يعانون من الحساسية."},
                {"level": "B2", "de": "Immer mehr junge Menschen leiden an Diabetes.", "ar": "يزداد عدد الشباب المصابين بالسكري."},
                {"level": "C1", "de": "Die Bevölkerung leidet an den Folgen.", "ar": "يعاني السكان من العواقب."},
            ],
        }

        def fake_post_groq(messages, *, temperature=0.2, timeout_sec=18.0):
            groq_calls.append({"messages": messages, "temperature": temperature})
            return mock_prep_groq

        gemini_guard = patch(
            "app.gemini_service._call_gemini_json",
            side_effect=AssertionError("Gemini must NEVER run in auto-enrich!"),
        )
        with gemini_guard, patch.object(coach_main, "AUTO_ENRICH_NEW_CLIPS", True), patch.object(
            coach_main, "AUTO_ENRICH_PACING_SEC", 0.01
        ), patch.object(coach_main, "AUTO_ENRICH_BACKOFF_SEC", 0.01), patch(
            "app.main.resolve_groq_api_key", return_value="gsk_test_mock"
        ), patch(
            "app.clip_lemma_service.resolve_groq_api_key", return_value="gsk_test_mock"
        ), patch(
            "app.clip_lemma_service._post_groq_json", side_effect=fake_post_groq
        ):
            with TestClient(app) as client:
                # Boot alone must NEVER auto-enrich existing old clips
                time.sleep(0.05)
                self.assertEqual(len(groq_calls), 0)

                # 2. Save prepositional verb 'leiden an' resolved from 'woran' with context_sentence
                ctx_sent = "Viele Menschen bekommen heute Diabetes, woran so viele junge Erwachsene leider leiden."
                t0 = time.perf_counter()
                r_post = client.post(
                    "/api/clips",
                    json={
                        "text": "leiden an",
                        "resolved_word": "leiden an",
                        "case_tag": "+ D",
                        "pronominal_note": "Woran? / daran",
                        "surface_form": "woran",
                        "context_sentence": ctx_sent,
                        "arabic_meaning": "يعاني من",
                        "label": "القراءة: Test",
                        "is_special": False,
                    },
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(r_post.status_code, 200)
                self.assertLess(elapsed_ms, 250.0)
                created = r_post.json()
                self.assertEqual(created["text"], "leiden an")
                self.assertEqual(created["case_tag"], "+ D")
                self.assertEqual(created["pronominal_note"], "Woran? / daran")
                self.assertEqual(created["surface_form"], "woran")
                self.assertEqual(created["context_sentence"], ctx_sent)
                self.assertIn(created["enrich_status"], ("queued", "enriching", "ready"))

                # Duplicate save does NOT create a second card
                r_dup = client.post(
                    "/api/clips",
                    json={
                        "text": "leiden an",
                        "case_tag": "+ D",
                        "arabic_meaning": "يعاني من",
                    },
                )
                self.assertEqual(r_dup.status_code, 200)
                self.assertEqual(r_dup.json()["id"], created["id"])

                # Wait briefly for sequential background worker to complete
                final_item = None
                for _ in range(40):
                    time.sleep(0.03)
                    items = client.get("/api/clips").json()["items"]
                    hit = next(x for x in items if x["id"] == created["id"])
                    if hit["enrich_status"] == "ready":
                        final_item = hit
                        break
                self.assertIsNotNone(final_item)
                # Only the 1 new clip triggered Groq (never the pre-existing old_clip!)
                self.assertEqual(len(groq_calls), 1)
                self.assertEqual(groq_calls[0]["temperature"], 0.15)
                self.assertIn(ctx_sent, groq_calls[0]["messages"][1]["content"])
                # Guardrail preserved 'leiden an' (never stripped to 'leiden' and never reverted to 'woran')
                self.assertEqual(final_item["text"], "leiden an")
                self.assertEqual(final_item["case_tag"], "+ D")
                self.assertEqual(final_item["surface_form"], "woran")
                self.assertEqual(final_item["synonyms"], ["erkranken an", "betroffen sein von"])
                self.assertEqual(len(final_item["rich_card"]["extra_examples"]), 5)
                self.assertIn("Dativ", final_item["grammar_explanation"])
                self.assertIn("Woran? / daran", final_item["grammar_explanation"])

                # Old pre-existing clip remained untouched & pending
                old_after = next(x for x in client.get("/api/clips").json()["items"] if x["id"] == old_clip["id"])
                self.assertEqual(old_after["enrich_status"], "pending")
                self.assertTrue(old_after["needs_enrichment"])

        # 3. Graceful 429 handling leaves clip cleanly marked needs_enrichment=True ('pending')
        from app.clip_lemma_service import ClipEnrichError

        clear_clips()
        with gemini_guard, patch.object(coach_main, "AUTO_ENRICH_NEW_CLIPS", True), patch.object(
            coach_main, "AUTO_ENRICH_PACING_SEC", 0.01
        ), patch.object(coach_main, "AUTO_ENRICH_BACKOFF_SEC", 0.01), patch(
            "app.main.resolve_groq_api_key", return_value="gsk_test_mock"
        ), patch(
            "app.clip_lemma_service.resolve_groq_api_key", return_value="gsk_test_mock"
        ), patch(
            "app.clip_lemma_service._post_groq_json",
            side_effect=ClipEnrichError("Rate limited", status_code=429),
        ):
            with TestClient(app) as client:
                r_429 = client.post(
                    "/api/clips",
                    json={"text": "geduldig", "arabic_meaning": "صبور"},
                )
                self.assertEqual(r_429.status_code, 200)
                cid_429 = r_429.json()["id"]
                pending_after = None
                for _ in range(40):
                    time.sleep(0.03)
                    items = client.get("/api/clips").json()["items"]
                    hit = next(x for x in items if x["id"] == cid_429)
                    if hit["enrich_status"] == "pending":
                        pending_after = hit
                        break
                self.assertIsNotNone(pending_after)
                self.assertTrue(pending_after["needs_enrichment"])

    def test_clip_multi_meaning_anti_poisoning_audit_and_diff(self):
        """
        Verifies:
        1) Anti-poisoning: Groq prompt does NOT pass old wrong `arabic_meaning` (e.g. `يُعْتَمَدُ على` for `verdanken`)
           as ground truth, uses temperature=0.15, and requests extra_meanings_ar + multi-meaning synonyms (' / ').
        2) Legacy v1 enriched cards lacking `multi_meaning_audited: true` are audited even with `force=False`
           (as well as `force=True` from per-card ↻), overwrite poisoned meaning/example, store `multi_meaning_audited: true`,
           deduplicate `extra_meanings_ar`, preserve multi-meaning synonyms (' / '), and return accurate `audit_diff`.
        3) Concrete single-meaning nouns keep `extra_meanings_ar == []` with zero padding.
        4) Subsequent `force=False` hits cache in 0 Groq calls; background worker for new clips uses upgraded prompt.
        """
        import time
        from unittest.mock import patch
        import app.main as coach_main
        from app.db import save_clip

        clear_clips()
        poisoned_v1 = save_clip(
            text="verdanken",
            arabic_meaning="يُعْتَمَدُ على",
            label="القراءة: B2",
            examples=[{"tag": "مثال أساسي", "de": "Wir verdanken dem Fortschritt viel.", "ar": "نحن نعتمد على التقدم كثيراً."}],
            synonyms=["schulden"],
            synonym_meta=[
                {
                    "schema_version": 3,
                    "word": "schulden",
                    "meaning_ar": "مدين بـ",
                    "when_short_ar": "يعني مستحق لشخص",
                    "pos": "verb",
                    "same_pos": True,
                    "match_pct": 80,
                    "register": "both",
                    "register_label_ar": "شارع وعمل",
                    "fits_main_sentence": False,
                    "swapped_example": None,
                    "swapped_example_ar": None,
                    "own_example": "Ich schulde dir noch zehn Euro.",
                    "own_example_ar": "ما زلت مديناً لك بعشرة يورو.",
                    "diff_ar": "يُستخدم للديون المالية غالباً",
                }
            ],
            usage_meta={
                "usage_schema_version": 7,
                "frequency": "medium",
                "context": "work",
                "headword_usage_pct": 82,
                "spoken_note": "تعبير ألماني رسمي",
                "headword_pos": "verb",
                "quick_example": "Wir verdanken dem Fortschritt viel.",
                "quick_example_ar": "نحن نعتمد على التقدم كثيراً.",
                "street_mode": "original_is_natural",
            },
            rich_card={
                "schema_version": 2,
                "base_word": "verdanken",
                "base_arabic": "يُعْتَمَدُ على",
                "extra_examples": [{"level": "A1", "de": "Ich verdanke dir viel.", "ar": "أعتمد عليك كثيراً."}],
            },
        )
        noun_clip = save_clip(text="das Tal", arabic_meaning="الوادي")

        captured_calls = []

        def fake_groq(messages, *, temperature=0.15, timeout_sec=18.0):
            captured_calls.append({"messages": messages, "temperature": temperature})
            user_msg = messages[1]["content"]
            if '"dennoch"' in user_msg:
                return {
                    "base_word": "dennoch",
                    "base_arabic": "مع ذلك",
                    "extra_meanings_ar": ["بالرغم من ذلك", "ومع هذا"],
                    "pos": "phrase",
                    "grammar_note": "Konjunktionaladverb",
                    "frequency_label": "🟢 يومي",
                    "frequency_pct": 88,
                    "register": "شارع وعمل",
                    "example_de": "Es regnet stark, dennoch gehen wir spazieren.",
                    "example_ar": "تمطر بغزارة، ومع ذلك نذهب للتنزه.",
                    "synonyms": [
                        {
                            "word": "trotzdem",
                            "arabic": "بالرغم من ذلك / مع ذلك",
                            "nuance_ar": "أكثر شيوعاً في المحادثة",
                            "similarity_pct": 92,
                            "fit": "fits_here",
                            "register": "شارع",
                            "swapped_example": "Es regnet stark, trotzdem gehen wir spazieren.",
                            "swapped_example_ar": "تمطر بغزارة، وبالرغم من ذلك نذهب للتنزه.",
                            "own_example": "Er war müde, trotzdem arbeitete er weiter.",
                            "own_example_ar": "كان متعباً، ومع ذلك واصل العمل.",
                        },
                        {
                            "word": "jedoch",
                            "arabic": "لكن / غير أن / ومع ذلك",
                            "nuance_ar": "أكثر استخداماً في العمل والكتابة",
                            "similarity_pct": 82,
                            "fit": "other_context",
                            "register": "عمل",
                            "swapped_example": None,
                            "swapped_example_ar": None,
                            "own_example": "Der Plan klingt gut, jedoch fehlen uns die Mittel.",
                            "own_example_ar": "تبدو الخطة جيدة، غير أننا نفتقر للوسائل.",
                        },
                    ],
                    "usage_meta": {
                        "frequency": "daily",
                        "context": "work",
                        "headword_usage_pct": 88,
                        "spoken_note": "أداة ربط أساسية في مستوى B2",
                        "street_mode": "original_is_natural",
                    },
                    "preposition_meta": {"has_preposition": False, "is_reflexive": False, "usage_mode": "direct_only", "items": [], "pattern_tip_ar": None},
                    "extra_examples": [
                        {"level": "A1", "de": "Es ist kalt, dennoch gehe ich raus.", "ar": "الجو بارد، ومع ذلك أخرج."},
                        {"level": "A2", "de": "Sie hatte Angst, dennoch sprach sie.", "ar": "كانت خائفة، ومع ذلك تحدثت."},
                        {"level": "B1", "de": "Der Zug hatte Verspätung, dennoch kamen wir pünktlich.", "ar": "تأخر القطار، ومع ذلك وصلنا في الموعد."},
                        {"level": "B2", "de": "Die Kosten sind hoch, dennoch lohnt sich das Projekt.", "ar": "التكاليف مرتفعة، ومع ذلك يستحق المشروع."},
                        {"level": "C1", "de": "Die Lage bleibt angespannt, dennoch besteht Hoffnung.", "ar": "يبقى الوضع متوتراً، ومع ذلك هناك أمل."},
                    ],
                }
            if '"das Tal"' in user_msg:
                return {
                    "base_word": "das Tal",
                    "base_arabic": "الوادي",
                    "extra_meanings_ar": [],
                    "pos": "noun",
                    "grammar_note": "Plural: die Täler",
                    "frequency_label": "🔵 متداول",
                    "frequency_pct": 74,
                    "register": "شارع وعمل",
                    "example_de": "Wir wandern durch das grüne Tal.",
                    "example_ar": "نحن نتنزه عبر الوادي الأخضر.",
                    "synonyms": [
                        {
                            "word": "die Senke",
                            "arabic": "المنخفض / الوهد",
                            "nuance_ar": "أصغر وأقل عمقاً من الوادي",
                            "similarity_pct": 75,
                            "fit": "other_context",
                            "register": "عمل",
                            "swapped_example": None,
                            "swapped_example_ar": None,
                            "own_example": "Das Wasser sammelt sich in der Senke.",
                            "own_example_ar": "يتجمع الماء في المنخفض.",
                        },
                        {
                            "word": "die Schlucht",
                            "arabic": "الخانق / المضيق الجبلي",
                            "nuance_ar": "وادي ضيق جداً بين جبلين",
                            "similarity_pct": 70,
                            "fit": "other_context",
                            "register": "شارع وعمل",
                            "swapped_example": None,
                            "swapped_example_ar": None,
                            "own_example": "Die Schlucht ist sehr tief.",
                            "own_example_ar": "المضيق الجبلي عميق جداً.",
                        },
                    ],
                    "usage_meta": {
                        "frequency": "medium",
                        "context": "street",
                        "headword_usage_pct": 74,
                        "spoken_note": "تستخدم للطبيعة والجغرافيا",
                        "street_mode": "original_is_natural",
                    },
                    "preposition_meta": {"has_preposition": False, "is_reflexive": False, "usage_mode": "direct_only", "items": [], "pattern_tip_ar": None},
                    "extra_examples": [
                        {"level": "A1", "de": "Das Tal ist schön.", "ar": "الوادي جميل."},
                        {"level": "A2", "de": "Wir fahren ins Tal.", "ar": "نسافر إلى الوادي."},
                        {"level": "B1", "de": "Im Tal liegt ein Dorf.", "ar": "تقع قرية في الوادي."},
                        {"level": "B2", "de": "Der Fluss fließt durch das Tal.", "ar": "يجري النهر عبر الوادي."},
                        {"level": "C1", "de": "Das Tal prägt das Klima der Region.", "ar": "يشكل الوادي مناخ المنطقة."},
                    ],
                }
            return {
                "base_word": "verdanken",
                "base_arabic": "يدين بالفضل لـ",
                "extra_meanings_ar": ["يرجع الفضل إلى", "يعود الفضل لـ", "يدين بالفضل لـ"],
                "pos": "verb",
                "grammar_note": "+ Dativ (jemandem) + Akkusativ (etwas) • Perfekt: hat verdankt",
                "frequency_label": "🔵 متداول",
                "frequency_pct": 82,
                "register": "شارع وعمل",
                "example_de": "Wir verdanken der modernen Medizin ein längeres Leben.",
                "example_ar": "نحن ندين بالفضل للطب الحديث في حياة أطول.",
                "synonyms": [
                    {
                        "word": "schulden",
                        "arabic": "يدين بـ / مستحق لـ",
                        "nuance_ar": "غالباً للديون أو الشكر المباشر",
                        "similarity_pct": 82,
                        "fit": "other_context",
                        "register": "شارع وعمل",
                        "swapped_example": None,
                        "swapped_example_ar": None,
                        "own_example": "Ich schulde dir meinen Dank.",
                        "own_example_ar": "أنا مدين لك بالشكر.",
                    },
                    {
                        "word": "zuschreiben",
                        "arabic": "ينسب إلى / يعزو إلى / يردّ إلى",
                        "nuance_ar": "أكثر رسمية عند تحليل الأسباب",
                        "similarity_pct": 80,
                        "fit": "other_context",
                        "register": "عمل",
                        "swapped_example": None,
                        "swapped_example_ar": None,
                        "own_example": "Man schreibt den Erfolg guter Planung zu.",
                        "own_example_ar": "يُعزى النجاح إلى التخطيط الجيد.",
                    },
                ],
                "usage_meta": {
                    "frequency": "medium",
                    "context": "work",
                    "headword_usage_pct": 82,
                    "spoken_note": "فعل مهم للتعبير عن العرفان بالفضل",
                    "street_mode": "original_is_natural",
                },
                "preposition_meta": {"has_preposition": False, "is_reflexive": False, "usage_mode": "direct_only", "items": [], "pattern_tip_ar": None},
                "extra_examples": [
                    {"level": "A1", "de": "Ich verdanke dir viel.", "ar": "أنا أدين لك بالكثير."},
                    {"level": "A2", "de": "Wir verdanken ihr diesen Erfolg.", "ar": "ندين لها بهذا النجاح."},
                    {"level": "B1", "de": "Er verdankt seinem Lehrer alles.", "ar": "هو يدين لمعلمه بكل شيء."},
                    {"level": "B2", "de": "Diesen Fortschritt verdanken wir der Forschung.", "ar": "ندين بهذا التقدم للبحث العلمي."},
                    {"level": "C1", "de": "Der Autor verdankt seinen Ruf diesem Roman.", "ar": "يدين الكاتب بشهرته لهذه الرواية."},
                ],
            }

        gemini_guard = patch(
            "app.gemini_service._call_gemini_json",
            side_effect=AssertionError("Gemini must NEVER run during clip audit!"),
        )
        with gemini_guard, patch.object(coach_main, "AUTO_ENRICH_NEW_CLIPS", True), patch.object(
            coach_main, "AUTO_ENRICH_PACING_SEC", 0.01
        ), patch(
            "app.main.resolve_groq_api_key", return_value="gsk_test_mock"
        ), patch(
            "app.clip_lemma_service.resolve_groq_api_key", return_value="gsk_test_mock"
        ), patch(
            "app.clip_lemma_service._post_groq_json", side_effect=fake_groq
        ):
            with TestClient(app) as client:
                # 1. GET /api/clips exposes multi_meaning_audited=False on legacy v1 card
                init_items = client.get("/api/clips").json()["items"]
                v1_item = next(x for x in init_items if x["id"] == poisoned_v1["id"])
                self.assertFalse(v1_item["multi_meaning_audited"])
                self.assertEqual(v1_item["extra_meanings_ar"], [])

                # 2. Auditing v1 card (even with force=False) runs Groq WITHOUT passing poisoned Arabic!
                r_audit = client.post(f"/api/clips/{poisoned_v1['id']}/enrich-rich", json={"force": False})
                self.assertEqual(r_audit.status_code, 200)
                self.assertEqual(len(captured_calls), 1)
                self.assertEqual(captured_calls[0]["temperature"], 0.15)
                prompt_blob = captured_calls[0]["messages"][0]["content"] + "\n" + captured_calls[0]["messages"][1]["content"]
                self.assertNotIn("يُعْتَمَدُ على", prompt_blob)
                self.assertIn("extra_meanings_ar", prompt_blob)

                ad = r_audit.json()
                self.assertFalse(ad["cached"])
                self.assertTrue(ad["multi_meaning_audited"])
                self.assertTrue(ad["rich_card"]["multi_meaning_audited"])
                self.assertEqual(ad["rich_card"]["schema_v"], 2)
                self.assertEqual(ad["arabic_meaning"], "يدين بالفضل لـ")
                self.assertEqual(ad["extra_meanings_ar"], ["يرجع الفضل إلى", "يعود الفضل لـ"])
                self.assertEqual(ad["rich_card"]["extra_meanings_ar"], ["يرجع الفضل إلى", "يعود الفضل لـ"])
                self.assertEqual(ad["synonym_meta"][0]["meaning_ar"], "يدين بـ / مستحق لـ")
                self.assertEqual(ad["synonym_meta"][1]["meaning_ar"], "ينسب إلى / يعزو إلى / يردّ إلى")
                self.assertIn("ندين بالفضل", ad["usage_meta"]["quick_example_ar"])
                self.assertEqual(
                    ad["audit_diff"],
                    {
                        "changed": True,
                        "old_word": "verdanken",
                        "new_word": "verdanken",
                        "old_arabic": "يُعْتَمَدُ على",
                        "new_arabic": "يدين بالفضل لـ",
                    },
                )

                # 3. Second call with force=False hits cache cleanly (0 extra Groq calls)
                r_cached = client.post(f"/api/clips/{poisoned_v1['id']}/enrich-rich", json={"force": False})
                self.assertEqual(r_cached.status_code, 200)
                self.assertTrue(r_cached.json()["cached"])
                self.assertFalse(r_cached.json()["audit_diff"]["changed"])
                self.assertEqual(len(captured_calls), 1)

                # 4. Per-card force=True re-audit runs Groq and reports changed=False when verified accurate
                r_force = client.post(f"/api/clips/{poisoned_v1['id']}/enrich-rich", json={"force": True})
                self.assertEqual(r_force.status_code, 200)
                self.assertEqual(len(captured_calls), 2)
                self.assertFalse(r_force.json()["cached"])
                self.assertFalse(r_force.json()["audit_diff"]["changed"])

                # 5. Concrete single-meaning noun gets extra_meanings_ar=[] with zero padding
                r_noun = client.post(f"/api/clips/{noun_clip['id']}/enrich-rich", json={"force": True})
                self.assertEqual(r_noun.status_code, 200)
                self.assertEqual(r_noun.json()["extra_meanings_ar"], [])
                self.assertTrue(r_noun.json()["multi_meaning_audited"])

                # 6. Fast POST /api/clips (<200ms) enqueues background worker using upgraded prompt
                t0 = time.perf_counter()
                r_new = client.post("/api/clips", json={"text": "dennoch", "arabic_meaning": "مع ذلك"})
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(r_new.status_code, 200)
                self.assertLess(elapsed_ms, 250.0)
                new_id = r_new.json()["id"]
                bg_done = None
                for _ in range(40):
                    time.sleep(0.02)
                    hit = next(x for x in client.get("/api/clips").json()["items"] if x["id"] == new_id)
                    if hit["enrich_status"] == "ready":
                        bg_done = hit
                        break
                self.assertIsNotNone(bg_done)
                self.assertTrue(bg_done["multi_meaning_audited"])
                self.assertEqual(bg_done["extra_meanings_ar"], ["بالرغم من ذلك", "ومع هذا"])
                self.assertEqual(bg_done["synonym_meta"][1]["meaning_ar"], "لكن / غير أن / ومع ذلك")

    def test_idiom_normalization_and_poisoned_save_healing(self):
        from unittest.mock import patch
        import time
        from app.clip_lemma_service import (
            is_poisoned_literal_translation,
            looks_inflected_german,
            normalize_german_lemma_local,
        )

        # Conjugated vor-sich-hin normalizes cleanly; infinitive spacing variants stay intact
        r_inf = normalize_german_lemma_local("vor sich hinarbeiten", arabic_meaning="العمل تجاه نفسك")
        self.assertEqual(r_inf["base_word"], "vor sich hinarbeiten")
        self.assertEqual(r_inf["base_arabic"], "يعمل في صمت بمفرده")
        self.assertFalse(looks_inflected_german("vor sich hinarbeiten"))

        r_sep = normalize_german_lemma_local("vor sich hin arbeiten", arabic_meaning="يعمل مقدمًا")
        self.assertEqual(r_sep["base_word"], "vor sich hin arbeiten")
        self.assertEqual(r_sep["base_arabic"], "يعمل في صمت بمفرده")

        r_conj = normalize_german_lemma_local("arbeitet vor sich hin")
        self.assertEqual(r_conj["base_word"], "vor sich hinarbeiten")
        self.assertEqual(r_conj["surface_form"], "arbeitet vor sich hin")
        self.assertEqual(r_conj["base_arabic"], "يعمل في صمت بمفرده")
        self.assertTrue(looks_inflected_german("arbeitet vor sich hin"))

        # Explicit mangled 'vor|hinarbeiten' lemma hint is rejected cleanly
        r_bad_hint = normalize_german_lemma_local("vor sich hinarbeiten", resolved_word="vor|hinarbeiten", arabic_meaning="يعمل مقدمًا")
        self.assertEqual(r_bad_hint["base_word"], "vor sich hinarbeiten")
        self.assertEqual(r_bad_hint["base_arabic"], "يعمل في صمت بمفرده")

        # Other common idioms
        r_kauf = normalize_german_lemma_local("in Kauf nehmen")
        self.assertEqual(r_kauf["base_word"], "in Kauf nehmen")
        self.assertIn("يتقب", r_kauf["base_arabic"])
        self.assertTrue(is_poisoned_literal_translation("vor sich hinarbeiten", "العمل تجاه نفسك"))
        self.assertTrue(is_poisoned_literal_translation("verdanken", "يُعْتَمَدُ على"))

        # Fast POST /api/clips heals poisoned literal meaning in <200ms with ZERO Gemini/Groq network calls
        with patch(
            "app.gemini_service._call_gemini_json",
            side_effect=AssertionError("Gemini must NEVER run on clip save!"),
        ), patch("app.main.AUTO_ENRICH_NEW_CLIPS", False):
            with TestClient(app) as client:
                t0 = time.perf_counter()
                resp = client.post(
                    "/api/clips",
                    json={
                        "text": "vor sich hinarbeiten",
                        "arabic_meaning": "العمل تجاه نفسك",
                        "label": "مضافة من القاموس",
                    },
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(resp.status_code, 200)
                self.assertLess(elapsed_ms, 250.0)
                data = resp.json()
                self.assertEqual(data["text"], "vor sich hinarbeiten")
                self.assertEqual(data["arabic_meaning"], "يعمل في صمت بمفرده")

    def test_groq_client_rotates_past_404_and_rate_limits_without_gemini(self):
        from unittest.mock import patch
        import httpx
        from app import clip_lemma_service

        groq_mod = clip_lemma_service._GROQ_MOD
        groq_mod.reset_groq_cooldowns()
        seen_models = []

        def fake_httpx_post(self_client, url, headers=None, json=None, **kwargs):
            model = (json or {}).get("model", "")
            seen_models.append(model)
            req = httpx.Request("POST", url)
            if model == "openai/gpt-oss-120b":
                return httpx.Response(
                    404,
                    request=req,
                    json={"error": {"message": "The model does not exist", "code": "model_not_found"}},
                )
            if model == "qwen/qwen3.8-27b":
                return httpx.Response(
                    429,
                    request=req,
                    headers={
                        "x-ratelimit-remaining-requests": "0",
                        "x-ratelimit-reset-requests": "10h0m0s",
                        "retry-after": "36000",
                    },
                    json={"error": {"message": "Rate limit reached"}},
                )
            return httpx.Response(
                200,
                request=req,
                headers={
                    "x-ratelimit-remaining-requests": "77",
                    "x-ratelimit-remaining-tokens": "6500",
                },
                json={"choices": [{"message": {"content": '{"ok": true, "model_used": "' + model + '"}'}}]},
            )

        try:
            with patch(
                "app.gemini_service._call_gemini_json",
                side_effect=AssertionError("Gemini must NEVER run!"),
            ), patch("app.clip_lemma_service.resolve_groq_api_key", return_value="gsk_test_mock"), patch.object(
                httpx.Client, "post", new=fake_httpx_post
            ):
                res1 = clip_lemma_service._post_groq_json(
                    [{"role": "user", "content": "test"}],
                    temperature=0.1,
                    timeout_sec=10.0,
                )
                self.assertEqual(res1["model_used"], "openai/gpt-oss-20b")
                self.assertEqual(
                    seen_models,
                    ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"],
                )

                # Second call skips 404 + daily-exhausted models and goes straight to openai/gpt-oss-20b
                seen_models.clear()
                res2 = clip_lemma_service._post_groq_json(
                    [{"role": "user", "content": "test2"}],
                    temperature=0.1,
                    timeout_sec=10.0,
                )
                self.assertEqual(res2["model_used"], "openai/gpt-oss-20b")
                self.assertEqual(seen_models, ["openai/gpt-oss-20b"])
        finally:
            groq_mod.reset_groq_cooldowns()

    def test_clips_enrich_rich_batch_chunking_partial_429_and_poisoned_override(self):
        from unittest.mock import patch
        from app import main as coach_main
        from app.clip_lemma_service import ClipEnrichError

        # Even if #1 was previously saved with poisoned literal Arabic, batch audit MUST NOT skip it!
        c1 = save_clip(
            text="vor sich hinarbeiten",
            arabic_meaning="العمل تجاه نفسك",
            synonyms=["allein arbeiten"],
            usage_meta={"frequency": "medium", "context": "work", "headword_usage_pct": 65, "quick_example": "Er arbeitet vor sich hin.", "quick_example_ar": "x"},
            synonym_meta=[{"schema_version": 3, "word": "allein arbeiten", "meaning_ar": "يعمل وحده", "pos": "phrase", "same_pos": True, "match_pct": 80, "register": "both", "fits_main_sentence": False, "own_example": "Er arbeitet allein.", "own_example_ar": "يعمل بمفرده."}],
            rich_card={"schema_v": 2, "multi_meaning_audited": True, "extra_examples": [{"level": "B2", "de": "Er arbeitet vor sich hin.", "ar": "يعمل."}]},
        )
        c2 = save_clip(text="verdanken", arabic_meaning="يُعْتَمَدُ على")
        c3 = save_clip(text="dennoch", arabic_meaning="مع ذلك")

        batch_calls = []

        def fake_post_groq(messages, *, temperature=0.15, timeout_sec=18.0):
            batch_calls.append(messages[1]["content"])
            txt = messages[1]["content"]
            # Simulate batch call returning c1 and c2, omitting c3 so fallback tries c3 and hits transient 429
            if '"vor sich hinarbeiten"' in txt and '"verdanken"' in txt:
                return {
                    "items": [
                        {
                            "id": c1["id"],
                            "base_word": "vor sich hinarbeiten",
                            "base_arabic": "العمل تجاه نفسك",  # Guardrail heals poisoned Groq output via curated idiom!
                            "extra_meanings_ar": ["يعمل بشكل منفرد ورتيب"],
                            "pos": "phrase",
                            "grammar_note": "تعبير اصطلاحي: vor sich hin + arbeiten",
                            "frequency_pct": 72,
                            "register": "شارع وعمل",
                            "example_de": "Kaum jemand möchte den ganzen Tag vor sich hinarbeiten.",
                            "example_ar": "لا يكاد أحد يرغب في العمل بمفرده في صمت طوال اليوم.",
                            "synonyms": [
                                {
                                    "word": "für sich arbeiten",
                                    "arabic": "يعمل لحساب نفسه / يعمل منفرداً",
                                    "nuance_ar": "يعبّر عن العمل باستقلالية",
                                    "similarity_pct": 84,
                                    "fit": "other_context",
                                    "register": "شارع وعمل",
                                    "swapped_example": None,
                                    "swapped_example_ar": None,
                                    "own_example": "Sie arbeitet am liebsten ruhig für sich.",
                                    "own_example_ar": "تفضل العمل بهدوء بمفردها.",
                                }
                            ],
                            "usage_meta": {"frequency": "medium", "context": "work", "headword_usage_pct": 72, "spoken_note": "تعبير شائع في بيئة العمل", "street_mode": "original_is_natural"},
                            "preposition_meta": {"has_preposition": False, "is_reflexive": False, "usage_mode": "direct_only", "items": [], "pattern_tip_ar": None},
                            "extra_examples": [{"level": "B2", "de": "Er arbeitet konzentriert vor sich hin.", "ar": "يعمل بتركيز في صمت بمفرده."}],
                        },
                        {
                            "id": c2["id"],
                            "base_word": "verdanken",
                            "base_arabic": "يدين بالفضل لـ",
                            "extra_meanings_ar": ["يرجع الفضل إلى"],
                            "pos": "verb",
                            "grammar_note": "Perfekt: hat verdankt",
                            "frequency_pct": 85,
                            "register": "شارع وعمل",
                            "example_de": "Wir verdanken der Forschung großen Fortschritt.",
                            "example_ar": "ندين للبحث العلمي بتقدم كبير.",
                            "synonyms": [
                                {
                                    "word": "schulden",
                                    "arabic": "يدين بـ / مستحق لـ",
                                    "nuance_ar": "للشكر والالتزام",
                                    "similarity_pct": 82,
                                    "fit": "other_context",
                                    "register": "شارع وعمل",
                                    "swapped_example": None,
                                    "swapped_example_ar": None,
                                    "own_example": "Ich schulde dir meinen Dank.",
                                    "own_example_ar": "أنا مدين لك بالشكر.",
                                }
                            ],
                            "usage_meta": {"frequency": "daily", "context": "work", "headword_usage_pct": 85, "spoken_note": "مهم للعرفان بالفضل", "street_mode": "original_is_natural"},
                            "preposition_meta": {"has_preposition": False, "is_reflexive": False, "usage_mode": "direct_only", "items": [], "pattern_tip_ar": None},
                            "extra_examples": [{"level": "B1", "de": "Ich verdanke dir diesen Erfolg.", "ar": "أدين لك بهذا النجاح."}],
                        },
                    ]
                }
            # Fallback call for c3 hits transient TPM 429 on first attempt, succeeds on second call
            if '"dennoch"' in txt and len(batch_calls) == 2:
                raise ClipEnrichError("Rate limit TPM", status_code=429, retry_after_sec=12.0, limit_type="tpm")
            return {
                "base_word": "dennoch",
                "base_arabic": "مع ذلك",
                "extra_meanings_ar": ["بالرغم من ذلك"],
                "pos": "phrase",
                "grammar_note": "Konjunktionaladverb",
                "frequency_pct": 88,
                "register": "شارع وعمل",
                "example_de": "Es regnet, dennoch gehen wir spazieren.",
                "example_ar": "تمطر، ومع ذلك نذهب للتنزه.",
                "synonyms": [
                    {
                        "word": "trotzdem",
                        "arabic": "بالرغم من ذلك / مع ذلك",
                        "nuance_ar": "أكثر شيوعاً يومياً",
                        "similarity_pct": 92,
                        "fit": "fits_here",
                        "register": "شارع",
                        "swapped_example": "Es regnet, trotzdem gehen wir spazieren.",
                        "swapped_example_ar": "تمطر، وبالرغم من ذلك نذهب للتنزه.",
                        "own_example": "Er war müde, trotzdem kam er mit.",
                        "own_example_ar": "كان متعباً، ومع ذلك حضر.",
                    }
                ],
                "usage_meta": {"frequency": "daily", "context": "work", "headword_usage_pct": 88, "spoken_note": "أداة ربط B2", "street_mode": "original_is_natural"},
                "preposition_meta": {"has_preposition": False, "is_reflexive": False, "usage_mode": "direct_only", "items": [], "pattern_tip_ar": None},
                "extra_examples": [{"level": "B1", "de": "Es ist spät, dennoch arbeite ich weiter.", "ar": "الوقت متأخر، ومع ذلك أواصل العمل."}],
            }

        with patch(
            "app.gemini_service._call_gemini_json",
            side_effect=AssertionError("Gemini must NEVER run!"),
        ), patch.object(coach_main, "AUTO_ENRICH_NEW_CLIPS", False), patch(
            "app.main.resolve_groq_api_key", return_value="gsk_test_mock"
        ), patch(
            "app.clip_lemma_service.resolve_groq_api_key", return_value="gsk_test_mock"
        ), patch(
            "app.clip_lemma_service._post_groq_json", side_effect=fake_post_groq
        ):
            with TestClient(app) as client:
                r1 = client.post(
                    "/api/clips/enrich-rich-batch",
                    json={"clip_ids": [c1["id"], c2["id"], c3["id"]], "force": False},
                )
                self.assertEqual(r1.status_code, 200)
                d1 = r1.json()
                self.assertEqual(d1["processed_count"], 2)
                self.assertEqual(d1["remaining_ids"], [c3["id"]])
                self.assertTrue(d1["rate_limited"])
                self.assertEqual(d1["limit_type"], "tpm")
                self.assertGreaterEqual(d1["retry_after_sec"], 12.0)

                item1 = next(x for x in d1["items"] if x["id"] == c1["id"])
                item2 = next(x for x in d1["items"] if x["id"] == c2["id"])
                self.assertEqual(item1["arabic_meaning"], "يعمل في صمت بمفرده")
                self.assertEqual(item2["arabic_meaning"], "يدين بالفضل لـ")

                # Resume remaining [c3["id"]]
                r2 = client.post(
                    "/api/clips/enrich-rich-batch",
                    json={"clip_ids": d1["remaining_ids"], "force": False},
                )
                self.assertEqual(r2.status_code, 200)
                d2 = r2.json()
                self.assertEqual(d2["processed_count"], 1)
                self.assertEqual(d2["remaining_ids"], [])
                self.assertFalse(d2["rate_limited"])
                self.assertEqual(d2["items"][0]["text"], "dennoch")

    def test_service_identity_and_dynamic_vocab_sync_url(self):
        """Verifies /health and /api/health expose german_coach identity and _sync_vocab_special_sync uses dynamic URL."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import json as _json
        import socket
        import threading
        from unittest.mock import patch

        client = TestClient(app)
        r1 = client.get("/health")
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json().get("service"), "german_coach")

        r2 = client.get("/api/health")
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json().get("service"), "german_coach")

        received = []

        class _SyncHandler(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length).decode("utf-8")
                received.append((self.path, _json.loads(body)))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            dyn_port = int(s.getsockname()[1])

        srv = ThreadingHTTPServer(("127.0.0.1", dyn_port), _SyncHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            from app.main import _sync_vocab_special_sync
            with patch.dict(os.environ, {"DB_PATH": "data/non_tmp_guard.db", "VOCAB_URL": f"http://127.0.0.1:{dyn_port}"}):
                _sync_vocab_special_sync("aufmerksam", True)
            self.assertEqual(len(received), 1)
            self.assertEqual(received[0][0], "/api/vocab/sync-special")
            self.assertEqual(received[0][1]["text"], "aufmerksam")
            self.assertTrue(received[0][1]["is_special"])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
