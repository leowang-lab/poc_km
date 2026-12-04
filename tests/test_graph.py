"""Knowledge-graph ETL stage (LightRAG), run for real with a scripted extraction model and the
local hash embedder: no key, no network. Skipped if lightrag-hku is not installed."""

from __future__ import annotations

import importlib.util
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import yaml
from _fake_extractor import FakeExtractor
from _support import SAMPLE_DATA, built_settings
from docx import Document

from km_assistant.config import Settings
from km_assistant.documents import build_index
from km_assistant.graph import GraphError, GraphRetriever, WordTokenizer, build_graph, graph_status, hash_embed
from km_assistant.ingest import ingest
from km_assistant.models import Decision
from km_assistant.pipeline import KnowledgeAssistant

HAS_LIGHTRAG = importlib.util.find_spec("lightrag") is not None


class LocalAdapterTests(unittest.TestCase):
    """The tokenizer and hash embedder LightRAG runs on (no LightRAG needed)."""

    def test_tokenizer_round_trips_and_counts_words(self):
        tok = WordTokenizer()
        text = "Cash of HK$120,000 must be logged.\n现金交易须记录"
        ids = tok.encode(text)
        self.assertEqual(tok.decode(ids), text)
        self.assertEqual(len(tok.encode("must be logged")), 3)
        self.assertEqual(len(tok.encode("现金交易")), 4)
        import copy

        self.assertIs(copy.deepcopy(tok), tok)

    def test_hash_embedding_is_deterministic_normalized_and_lexical(self):
        import numpy as np

        a, b, c = hash_embed(["material outsourcing approval", "approval of material outsourcing", "cash threshold"])
        self.assertAlmostEqual(float(np.linalg.norm(a)), 1.0, places=5)
        self.assertTrue(np.array_equal(a, hash_embed(["material outsourcing approval"])[0]))
        self.assertGreater(float(a @ b), 0.5)
        self.assertLess(abs(float(a @ c)), 0.2)


@unittest.skipUnless(HAS_LIGHTRAG, "lightrag-hku not installed")
class GraphETLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.var = Path(tempfile.mkdtemp(prefix="km-graph-test-"))
        cls.settings = replace(built_settings(), var_dir=cls.var, graph="lightrag")
        cls.extractor = FakeExtractor()
        cls.report = ingest(cls.settings, graph=True, llm=cls.extractor)["graph"]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.var, ignore_errors=True)

    def test_first_run_loads_every_chunk_and_writes_manifest(self):
        r = self.report
        self.assertEqual((r.documents, r.chunks_eligible, r.inserted, r.failed), (4, 27, 27, []))
        self.assertGreater(r.entities, 20)
        self.assertGreater(r.relationships, 10)
        status = graph_status(self.settings)
        self.assertEqual((status["chunks"], status["embedding"]), (27, "hash:512"))

    def test_extractor_sees_context_header(self):
        self.assertTrue(any("Document: Outsourcing Policy v1.1 (Outsourcing_Policy.docx)" in p for p in self.extractor.prompts))

    def test_rerun_is_incremental(self):
        again = build_graph(self.settings, llm=FakeExtractor())
        self.assertEqual((again.inserted, again.unchanged, again.deleted), (0, 27, 0))

    def test_graph_finds_clauses_and_maps_them_to_original_chunks(self):
        keys = GraphRetriever(self.settings).search("Who approves material outsourcing arrangements?", 12, 8)
        self.assertTrue(keys and all(k.startswith("km-") for k in keys))
        assistant = KnowledgeAssistant(self.settings)
        try:
            docs = assistant.docs.hydrate(keys, "material outsourcing approval")
            self.assertIn("Section 2 Material outsourcing approval", [d.locator for d in docs])
            self.assertTrue(all(d.retrieved_by == "graph" for d in docs))
            result = assistant.ask("Who must approve a material outsourcing arrangement?")
            self.assertEqual(result.decision, Decision.ANSWER)
            self.assertTrue(any("graph" in d.retrieved_by for d in result.documents))
            self.assertIn("Board Risk Committee", result.answer)
            # The relevance gate still applies to graph hits: out-of-corpus questions abstain.
            self.assertEqual(assistant.ask("What is the bank's policy on cryptocurrency custody?").decision, Decision.ABSTAIN)
        finally:
            assistant.close()

    def test_missing_graph_falls_back_to_keywords_and_says_so(self):
        empty = replace(self.settings, var_dir=built_settings().var_dir)  # stores without a graph
        assistant = KnowledgeAssistant(empty)
        try:
            result = assistant.ask("Who must approve a material outsourcing arrangement?")
        finally:
            assistant.close()
        self.assertEqual(result.decision, Decision.ANSWER)
        self.assertTrue(any("Knowledge graph unavailable" in x for x in result.limitations))

    def test_embedding_change_requires_rebuild(self):
        manifest_path = self.settings.graph_dir / "km_manifest.json"
        original = manifest_path.read_text(encoding="utf-8")
        try:
            manifest_path.write_text(json.dumps({**json.loads(original), "embedding": "openai:other:1536"}), encoding="utf-8")
            with self.assertRaisesRegex(GraphError, "embeddings"):
                GraphRetriever(self.settings)
            with self.assertRaisesRegex(GraphError, "--rebuild"):
                build_graph(self.settings, llm=FakeExtractor())
        finally:
            manifest_path.write_text(original, encoding="utf-8")


@unittest.skipUnless(HAS_LIGHTRAG, "lightrag-hku not installed")
class GraphSanitizationTests(unittest.TestCase):
    """Eligibility, masking before the LLM, and deletion of documents that disappear."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="km-graph-etl-"))
        self.addCleanup(shutil.rmtree, self.root, True)
        docs = self.root / "data" / "documents"
        docs.mkdir(parents=True)
        self.write_docx(docs / "Branch_Contacts.docx", "Section 1 Escalation contacts",
                        "Branch managers escalate outages to the Duty Officer on 9123 4567 within one hour.")
        self.write_docx(docs / "Vendor_Standard.docx", "Section 1 Vendor reviews",
                        "The Vendor Management Office reviews critical vendors every year.")
        self.write_docx(docs / "Draft_Memo.docx", "Section 1 Draft", "The Strategy Team is drafting a memo.")
        (docs / "catalog.yaml").write_text(yaml.safe_dump({"Draft_Memo.docx": {"title": "Draft memo", "graph": False}}))
        base = Settings.from_env(llm="off", data_dir=SAMPLE_DATA)
        self.settings = replace(base, data_dir=self.root / "data", var_dir=self.root / "var", graph="lightrag")
        build_index(self.settings.docs_db, self.settings.documents_dir)

    @staticmethod
    def write_docx(path: Path, heading: str, text: str) -> None:
        doc = Document()
        doc.add_heading(heading, level=1)
        doc.add_paragraph(text)
        doc.save(path)

    def test_pii_is_masked_before_extraction_and_ineligible_documents_are_skipped(self):
        extractor = FakeExtractor()
        report = build_graph(self.settings, llm=extractor)
        self.assertEqual(report.documents_skipped, {"Draft_Memo.docx": "graph: false in catalog.yaml"})
        self.assertEqual((report.chunks_eligible, report.chunks_redacted, report.inserted), (2, 1, 2))
        sent = "\n".join(extractor.prompts)
        self.assertNotIn("9123 4567", sent)  # the raw phone number never reaches the LLM
        self.assertIn("Duty Officer", sent)
        self.assertNotIn("Strategy Team", sent)

        (self.settings.documents_dir / "Vendor_Standard.docx").unlink()
        build_index(self.settings.docs_db, self.settings.documents_dir)
        again = build_graph(self.settings, llm=FakeExtractor())
        self.assertEqual((again.deleted, again.inserted, again.unchanged), (1, 0, 1))
        manifest = json.loads((self.settings.graph_dir / "km_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual({c["source"] for c in manifest["chunks"].values()}, {"Branch_Contacts.docx"})

    def test_no_extraction_llm_is_a_clear_error(self):
        with self.assertRaisesRegex(GraphError, "extraction LLM"):
            build_graph(self.settings)


if __name__ == "__main__":
    unittest.main()
