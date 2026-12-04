from __future__ import annotations

import sqlite3
import unittest

from _support import built_settings

from km_assistant.structured import TemplateRegistry


class TemplateRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = built_settings()
        cls.registry = TemplateRegistry(s.sql_templates, s.warehouse_db)
        cls.controls = cls.registry.templates["control_review_completion"]

    @classmethod
    def tearDownClass(cls):
        cls.registry.close()

    def resolve(self, question, proposed=None):
        return self.registry.resolve_params(self.controls, question, proposed)

    def test_quarter_formats(self):
        for question, expected in [
            ("in 2026-Q2", "2026-Q2"),
            ("for Q2 2026", "2026-Q2"),
            ("2026 q1 figures", "2026-Q1"),
        ]:
            with self.subTest(question=question):
                params, notes, errors = self.resolve(question)
                self.assertEqual((params["quarter"], errors), (expected, []))

    def test_missing_quarter_uses_latest_and_says_so(self):
        params, notes, errors = self.resolve("completion rate for retail")
        self.assertEqual(params["quarter"], "2026-Q3")
        self.assertTrue(any("latest" in n for n in notes))

    def test_unknown_quarter_is_an_error_not_a_guess(self):
        params, notes, errors = self.resolve("in 2025-Q4")
        self.assertIsNone(params["quarter"])
        self.assertIn("No data for 2025-Q4", errors[0])

    def test_enum_aliases_and_ambiguity(self):
        params, _, _ = self.resolve("retail in 2026-Q3")
        self.assertEqual(params["business_unit"], "Retail Banking")
        params, notes, _ = self.resolve("retail and operations in 2026-Q3")
        self.assertIsNone(params["business_unit"])
        self.assertTrue(notes)

    def test_proposed_values_must_be_in_allowlist(self):
        params, _, _ = self.resolve("2026-Q3", {"business_unit": "x' OR 1=1 --", "quarter": "DROP TABLE"})
        self.assertIsNone(params["business_unit"])
        self.assertEqual(params["quarter"], "2026-Q3")

    def test_execute_returns_exact_fields_and_rendered_rows(self):
        params, _, _ = self.resolve("operations 2026-Q3")
        evidence = self.registry.execute(self.controls, params, max_rows=20)
        self.assertEqual(evidence.state, "OK")
        row = dict(zip(evidence.columns, evidence.rows[0]))
        self.assertEqual((row["reviews_completed"], row["reviews_scheduled"], row["completion_rate_pct"]), (125, 142, 88.0))
        self.assertIn("88.0%", evidence.row_texts[0])

    def test_connection_is_read_only(self):
        for statement in ("DELETE FROM complaints", "INSERT INTO complaints VALUES ('x','y',1,1,1)", "DROP TABLE complaints"):
            with self.subTest(statement=statement), self.assertRaises(sqlite3.DatabaseError):
                self.registry.conn.execute(statement)


if __name__ == "__main__":
    unittest.main()
