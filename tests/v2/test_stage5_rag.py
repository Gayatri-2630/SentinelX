"""Tests for extractive grounding, retrieval and provider-unavailable fallback."""
import copy
import tempfile
import unittest
from pathlib import Path
from src.v2.rag.retrieval import Retriever, load_corpus
from src.v2.rag.assistant import DiagnosticAssistant

class FakeProvider:
    embedding_model="fake-v1"
    generation_model="fake-generation"
    def __init__(self, fail=False, ids=None):
        self.fail=fail
        self.ids=ids
        self.embed_calls=[]
        self.selections=[]
    def embed(self,texts,task):
        self.embed_calls.append(task)
        if self.fail:raise TimeoutError("offline")
        return [[1.,len(t)%7+1.] for t in texts]
    def select(self,question,passages):
        self.selections.append((question,[p.id for p in passages]))
        if self.fail:raise TimeoutError("offline")
        return self.ids if self.ids is not None else [passages[0].id]

class RagTests(unittest.TestCase):
    def test_corpus_sources_exist(self):
        docs=load_corpus()
        self.assertEqual(len(docs),len({p.id for p in docs}))
        self.assertGreaterEqual(len(docs),10)

    def test_offline_grounded(self):
        result=DiagnosticAssistant().ask("Why does stale telemetry produce UNKNOWN?")
        self.assertFalse(result["abstained"])
        self.assertIn("engine-unknown",[p["id"] for p in result["evidence"]])
        self.assertEqual(result["mode"],"offline_extract")
        for p in result["evidence"]:
            self.assertIn(p["text"],result["answer"])
            self.assertIn(f"[{p['id']}]",result["answer"])

    def test_unrelated_abstains_without_api(self):
        provider=FakeProvider()
        result=DiagnosticAssistant(provider=provider).ask("Describe a chocolate cake recipe")
        self.assertTrue(result["abstained"])
        self.assertEqual(provider.embed_calls,[])
        self.assertEqual(provider.selections,[])

    def test_api_failure_falls_back(self):
        with tempfile.TemporaryDirectory() as d:
            p=FakeProvider(fail=True)
            a=DiagnosticAssistant(Retriever(provider=p,cache_dir=d),p)
            result=a.ask("Why does stale telemetry produce UNKNOWN?")
        self.assertEqual(result["mode"],"offline_extract")
        self.assertIn("embedding_unavailable",result["warning"])
        self.assertIn("generation_unavailable",result["warning"])
        self.assertTrue(result["evidence"])

    def test_unknown_id_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=FakeProvider(ids=["fabricated","<script>"])
            result=DiagnosticAssistant(Retriever(provider=p,cache_dir=d),p).ask("What does engine RUL mean?")
        self.assertEqual(result["mode"],"offline_extract")
        self.assertIn("generation_unavailable",result["warning"])
        self.assertNotIn("fabricated",result["answer"])
        self.assertNotIn("<script>",result["answer"])

    def test_semantic_path_and_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p=FakeProvider()
            a=DiagnosticAssistant(Retriever(provider=p,cache_dir=d),p)
            r=a.ask("What does engine RUL mean?")
            self.assertEqual(r["retrieval_mode"],"hybrid")
            self.assertEqual(r["mode"],"llm_evidence_selection")
            self.assertEqual(len(r["evidence"]),1)
            p2=FakeProvider()
            DiagnosticAssistant(Retriever(provider=p2,cache_dir=d),p2).ask("What does engine RUL mean?")
            self.assertEqual(p2.embed_calls,["RETRIEVAL_QUERY"])

    def test_local_event_is_read_only_and_not_transmitted(self):
        evt={"domain":"battery","state":"WATCH","soh_pct":86.5,"private":"not sent"}
        before=copy.deepcopy(evt)
        with tempfile.TemporaryDirectory() as d:
            p=FakeProvider()
            a=DiagnosticAssistant(Retriever(provider=p,cache_dir=d),p)
            r=a.ask("What is battery SOH?",event=evt)
        self.assertEqual(evt,before)
        self.assertEqual(r["context"],{"domain":"battery","state":"WATCH","soh_pct":86.5})
        self.assertNotIn("private",str(p.selections))
        self.assertNotIn("86.5",str(p.selections))

    def test_bad_question_or_event_rejected(self):
        a=DiagnosticAssistant()
        for q in ("","x"*1201):
            with self.assertRaises(ValueError):a.ask(q)
        with self.assertRaises(ValueError):
            a.ask("What is battery SOH?",event={"domain":"battery","state":"SAFE"})
        with self.assertRaises(ValueError):
            a.ask("What is battery SOH?",event={"domain":"battery","state":"WATCH","soh_pct":float("nan")})

    def test_llm_abstention(self):
        with tempfile.TemporaryDirectory() as d:
            p=FakeProvider(ids=[])
            r=DiagnosticAssistant(Retriever(provider=p,cache_dir=d),p).ask("What is battery SOH?")
        self.assertTrue(r["abstained"])
        self.assertEqual(r["mode"],"llm_evidence_selection")

if __name__=="__main__":
    unittest.main()
