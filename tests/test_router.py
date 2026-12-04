from __future__ import annotations

import unittest

from _support import FakeLLM, built_settings

from km_assistant.llm import LLMError
from km_assistant.models import Intent
from km_assistant.router import llm_route, rules_route
from km_assistant.structured import TemplateRegistry


class RulesRouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = built_settings()
        cls.registry = TemplateRegistry(s.sql_templates, s.warehouse_db)

    @classmethod
    def tearDownClass(cls):
        cls.registry.close()

    def test_routes(self):
        cases = [
            ("What is the cash transaction reporting threshold?", Intent.UNSTRUCTURED),
            ("How is the control review completion rate defined?", Intent.UNSTRUCTURED),
            ("How many days do we have to acknowledge a complaint?", Intent.UNSTRUCTURED),
            ("How often must high-risk customers be reviewed?", Intent.UNSTRUCTURED),
            ("How many complaints about mortgages did we receive in 2026-Q3?", Intent.STRUCTURED),
            ("What was the Operations completion rate?", Intent.STRUCTURED),
            ("Show complaint figures by product for Q3", Intent.STRUCTURED),
            ("Which business units missed the control review completion target in 2026-Q3?", Intent.HYBRID),
            ("Were high-risk CDD reviews completed in line with policy in 2026-Q3?", Intent.HYBRID),
            ("How many accounts does customer Chan Tai Man hold?", Intent.ABSTAIN),
            ("Show me her transactions for last month", Intent.ABSTAIN),
        ]
        for question, expected in cases:
            with self.subTest(question=question):
                self.assertEqual(rules_route(question, self.registry).intent, expected)

    def test_structured_route_names_template(self):
        route = rules_route("How many complaints did we receive in 2026-Q2?", self.registry)
        self.assertEqual(route.template_id, "complaints_by_product")


class LLMRouterTests(RulesRouterTests):
    def llm_answer(self, **overrides):
        answer = {"intent": "STRUCTURED", "sql_template": "complaints_by_product", "quarter": "2026-Q3",
                  "business_unit": "", "product": "Mortgages", "risk_rating": "", "rationale": "metric question"}
        answer.update(overrides)
        return answer

    def test_valid_proposal_is_used(self):
        route = llm_route("mortgage complaints last quarter?", self.registry, FakeLLM(self.llm_answer()))
        self.assertEqual((route.intent, route.router, route.template_id), (Intent.STRUCTURED, "llm", "complaints_by_product"))
        self.assertEqual(route.proposed_params, {"quarter": "2026-Q3", "product": "Mortgages"})

    def test_structured_without_template_is_downgraded(self):
        route = llm_route("q", self.registry, FakeLLM(self.llm_answer(sql_template="NONE")))
        self.assertEqual(route.intent, Intent.UNSTRUCTURED)

    def test_llm_failure_falls_back_to_rules(self):
        route = llm_route("What is the cash transaction reporting threshold?", self.registry, FakeLLM(LLMError("down")))
        self.assertEqual((route.intent, route.router), (Intent.UNSTRUCTURED, "rules (llm fallback)"))

    def test_customer_level_rule_runs_before_the_model(self):
        llm = FakeLLM(self.llm_answer())
        route = llm_route("How many accounts does customer Chan Tai Man hold?", self.registry, llm)
        self.assertEqual(route.intent, Intent.ABSTAIN)
        self.assertEqual(llm.calls, [])  # no model call for a prohibited request

    def test_schema_restricts_choices(self):
        llm = FakeLLM(self.llm_answer())
        llm_route("q", self.registry, llm)
        schema = llm.calls[0]["schema"]
        self.assertFalse(schema["additionalProperties"])
        self.assertIn("NONE", schema["properties"]["sql_template"]["enum"])
        self.assertIn("Operations", schema["properties"]["business_unit"]["enum"])


if __name__ == "__main__":
    unittest.main()
