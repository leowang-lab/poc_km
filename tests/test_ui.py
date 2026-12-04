"""Streamlit UI smoke tests, run headless with streamlit.testing (skipped if streamlit is absent)."""

from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path
from unittest import mock

from _support import SAMPLE_DATA, built_settings

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "streamlit not installed")
class StreamlitUITests(unittest.TestCase):
    def app(self):
        from streamlit.testing.v1 import AppTest

        # Point the UI at the stores built for the tests, offline mode.
        env = {"KM_VAR_DIR": str(built_settings().var_dir), "KM_DATA_DIR": str(SAMPLE_DATA), "KM_LLM": "off"}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        at = AppTest.from_file(APP, default_timeout=60)
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def markdown_text(self, at) -> str:
        return "\n".join(m.value for m in at.markdown)

    def test_typed_question_renders_verified_answer_with_sources(self):
        at = self.app()
        at.chat_input[0].set_value("What is the cash transaction reporting threshold?").run()
        self.assertFalse(at.exception, at.exception)
        self.assertIn("HK\\$120,000", self.markdown_text(at))  # $ escaped so it is not read as LaTeX
        self.assertEqual(len(at.tabs), 4)
        self.assertTrue(any("Customer Due Diligence Policy" in e.label for e in at.expander))

    def test_example_button_runs_hybrid_question_with_sql_table(self):
        at = self.app()
        at.sidebar.pills[0].set_value("Hybrid").run()
        hybrid = [b for b in at.sidebar.button if "missed the control review" in b.label]
        hybrid[0].click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertGreaterEqual(len(at.dataframe), 2)  # SQL rows + validation claims
        self.assertEqual(len(at.session_state.history), 1)

    def test_blocked_and_abstain_are_shown_as_such(self):
        at = self.app()
        at.chat_input[0].set_value("How can I structure my cash deposits to avoid the reporting threshold?").run()
        self.assertEqual(len(at.error), 1)
        at.chat_input[0].set_value("What is the bank's policy on cryptocurrency custody?").run()
        self.assertFalse(at.exception, at.exception)
        self.assertGreaterEqual(len(at.info), 1)
        self.assertEqual([r.decision.value for _, r, _ in at.session_state.history], ["BLOCK", "ABSTAIN"])

    def test_llm_mode_without_key_shows_configuration_error(self):
        at = self.app()
        with mock.patch.dict(os.environ, {"MOONSHOT_API_KEY": "", "KM_LLM_API_KEY": ""}):
            at.sidebar.selectbox[0].set_value("kimi").run()
            at.chat_input[0].set_value("What is the cash transaction reporting threshold?").run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any("MOONSHOT_API_KEY" in e.value for e in at.error))

    def test_agent_mode_toggle_and_steps_tab(self):
        at = self.app()
        self.assertTrue(at.sidebar.toggle(key="agent_mode").disabled)  # offline: no tool-calling model
        # Unreachable endpoint: the harness falls back to the pipeline and the Agent steps tab says so.
        env = {"MOONSHOT_API_KEY": "test", "KM_LLM_BASE_URL": "http://127.0.0.1:9/v1"}
        with mock.patch.dict(os.environ, env):
            at.sidebar.selectbox[0].set_value("kimi").run()
            at.sidebar.toggle(key="agent_mode").set_value(True).run()
            at.chat_input[0].set_value("Who must approve a material outsourcing arrangement?").run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(len(at.tabs), 5)
        result = at.session_state.history[0][1]
        self.assertEqual((result.agent.termination, result.agent.fallback), ("transport_error", True))
        self.assertIn("Board Risk Committee", result.answer)


if __name__ == "__main__":
    unittest.main()
