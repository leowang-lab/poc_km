from __future__ import annotations

import unittest

from km_assistant.config import Thresholds
from km_assistant.models import Claim, DocEvidence, SQLEvidence
from km_assistant.validator import validate

DOC = DocEvidence(
    id="D1", source="policy.pdf", title="Control Testing Standard", version="2.0", effective_date="2026-01-01",
    locator="Section 3 Targets", score=-5.0, coverage=0.9,
    text="Each business unit must achieve a control review completion rate of at least 95% in every quarter.",
)
SQL = SQLEvidence(
    id="S1", template_id="control_review_completion", template_version=1, title="Control review completion by business unit",
    params={"quarter": "2026-Q3", "business_unit": "Operations"}, state="OK",
    columns=["quarter", "business_unit", "reviews_scheduled", "reviews_completed", "completion_rate_pct"],
    rows=[["2026-Q3", "Operations", 142, 125, 88.0]],
    row_texts=["Operations completed 125 of 142 scheduled control reviews in 2026-Q3 (88.0% completion rate)."],
)


def check(text, citations):
    report = validate([Claim(text, citations)], [DOC], SQL, Thresholds())
    claim = (report.kept + report.removed)[0]
    return claim.supported, claim.reasons


class ValidatorTests(unittest.TestCase):
    def test_verbatim_quote_is_supported(self):
        self.assertEqual(check(DOC.text, ["D1"]), (True, []))

    def test_cross_source_comparison_citing_both_is_supported(self):
        ok, reasons = check("Operations completed 88.0% of its scheduled control reviews in 2026-Q3, below the 95% target.", ["S1", "D1"])
        self.assertTrue(ok, reasons)

    def test_number_not_in_evidence_is_rejected(self):
        ok, reasons = check("Operations completed 88.4% of its scheduled control reviews in 2026-Q3.", ["S1"])
        self.assertFalse(ok)
        self.assertIn("NUMBER_NOT_IN_EVIDENCE:88.4", reasons)

    def test_derived_number_is_rejected(self):
        # 95 - 88 = 7 is arithmetic the model did; it is not an approved result field.
        ok, reasons = check("Operations was 7 percentage points below the 95% target in 2026-Q3.", ["S1", "D1"])
        self.assertFalse(ok)
        self.assertIn("NUMBER_NOT_IN_EVIDENCE:7", reasons)

    def test_number_from_the_wrong_source_is_rejected(self):
        ok, reasons = check("Each business unit must achieve a completion rate of at least 95% in every quarter.", ["S1"])
        self.assertFalse(ok)
        self.assertIn("NUMBER_NOT_IN_EVIDENCE:95", reasons)

    def test_citations_are_required_and_must_exist(self):
        self.assertIn("NO_CITATION", check(DOC.text, [])[1])
        self.assertIn("UNKNOWN_CITATION:D7", check(DOC.text, ["D7"])[1])

    def test_unrelated_claim_has_low_term_support(self):
        ok, reasons = check("Material outsourcing arrangements require Board Risk Committee approval.", ["D1"])
        self.assertFalse(ok)
        self.assertTrue(any(r.startswith("LOW_TERM_SUPPORT") for r in reasons))

    def test_sql_evidence_that_failed_is_not_citable(self):
        failed = SQLEvidence(id="S1", template_id="t", template_version=1, title="t", params={}, state="NO_ROWS")
        report = validate([Claim("Operations completed 125 reviews.", ["S1"])], [], failed, Thresholds())
        self.assertIn("UNKNOWN_CITATION:S1", report.removed[0].reasons)


if __name__ == "__main__":
    unittest.main()
