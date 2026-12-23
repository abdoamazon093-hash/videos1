"""Shared pytest bootstrap ensuring isolated test DB and disabled Coach URL regardless of test order."""

import os

os.environ["DB_PATH"] = "/tmp/test_vocab_tutor_isolated.db"
os.environ["COACH_URL"] = "http://127.0.0.1:9"
