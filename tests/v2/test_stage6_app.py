"""Local application contract tests: mocked predictors, real SQLite and RAG."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from fastapi.testclient import TestClient
from src.v2.app.api import create_app
from src.v2.app.service import MonitoringService
from src.v2.app.store import EventStore

class FakeEngine:
    def __init__(self):
        self.anomaly_scorer=SimpleNamespace(available=True,close=lambda:None)
        self.resets=0
    def reset_all(self):self.resets+=1
    def process_event(self,e):
        return SimpleNamespace(to_dict=lambda:dict(current_state="WATCH",
            disposition="ACCEPTED",rul_cycles=44.5,reason_codes=["TEST_FIXTURE"],
            anomaly_available=True,is_anomaly=False,total_processing_ms=1.1,range_warning_count=0))

class FakeBattery:
    def predict(self,*args):return 85.0

class AppTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store=EventStore(sqlite_path=Path(self.tmp.name)/"history.sqlite3")
        self.service=MonitoringService(self.store,FakeEngine(),FakeBattery(),clock=lambda:1000.0)
        self.client=TestClient(create_app(self.store,self.service))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__,None,None,None)
    def battery(self,cycle=1,ts=999.0,asset="cell-a",**extra):
        body=dict(asset_id=asset,cycle=cycle,observed_at=ts,time_seconds=list(range(0,601,30)),
            voltage=[4.0-j*0.015 for j in range(21)],current=[-1.1]*21)
        body.update(extra)
        return self.client.post("/api/telemetry/battery",json=body)
    def engine(self,**extra):
        body=dict(asset_id="engine-a",cycle=1,settings={},sensors={})
        body.update(extra)
        return self.client.post("/api/telemetry/engine",json=body)
    def test_page_and_health(self):
        self.assertIn("Asset monitoring",self.client.get("/").text)
        self.assertEqual(self.client.get("/static/app.js").status_code,200)
        h=self.client.get("/api/health").json()
        self.assertEqual(h["database"],"sqlite")
        self.assertTrue(h["engine_rul_ready"] and h["battery_soh_ready"] and h["engine_anomaly_ready"])
    def test_battery_order_persistence_and_stale(self):
        first=self.battery().json()
        self.assertEqual(first["state"],"UNKNOWN")
        dup=self.battery().json()
        self.assertEqual(dup["disposition"],"REJECTED_ORDER_OR_DUPLICATE")
        second=self.battery(2,999.5).json()
        self.assertEqual(second["state"],"WATCH")
        stale=self.battery(3,900).json()
        # Earlier timestamp triggers order rejection before freshness.
        self.assertEqual(stale["disposition"],"REJECTED_ORDER_OR_DUPLICATE")
        future=self.battery(3,1100).json()
        self.assertEqual(future["state"],"UNKNOWN")
        self.assertEqual(future["disposition"],"REJECTED_TIMESTAMP")
        self.assertEqual(self.battery(3,1000).json()["state"],"UNKNOWN")
    def test_history_roundtrip(self):
        e=self.engine().json();b=self.battery().json()
        fresh=EventStore(sqlite_path=self.store.path);fresh.initialize()
        self.assertEqual(fresh.get(e["event_id"]),e)
        self.assertEqual(fresh.history("battery"),[b])
        self.assertEqual(fresh.history(asset="' OR 1=1 --"),[])
        self.assertEqual(len(self.client.get("/api/history?current_run=true").json()),2)
        self.assertEqual(self.client.get("/api/history?limit=501").status_code,422)
    def test_unknown_model_and_protocol(self):
        self.assertEqual(self.battery(current=[-0.5]*21).json()["state"],"UNKNOWN")
        self.service.battery=None
        self.assertIn("BATTERY_MODEL_UNAVAILABLE",self.battery(asset="cell-b").json()["reason_codes"])
        self.service.engine=None
        e=self.engine().json()
        self.assertIsNone(e["value"]);self.assertEqual(e["state"],"UNKNOWN")
    def test_input_validation(self):
        self.assertEqual(self.engine(cycle=True).status_code,422)
        self.assertEqual(self.engine(asset_id="<script>").status_code,422)
        self.assertEqual(self.battery(current=[True]*21).status_code,422)
        self.assertEqual(self.battery(soh_pct=90).status_code,422)
        self.assertEqual(self.battery(time_seconds=[]).status_code,422)
    def test_storage_failure_resets_state(self):
        self.battery()
        with patch.object(self.store,"append",side_effect=RuntimeError("failure")):
            self.assertEqual(self.battery(2,1000).status_code,503)
            self.assertEqual(self.engine().status_code,503)
        self.assertEqual(self.service.engine.resets,1)
        self.assertEqual(self.battery(3,1000).json()["state"],"UNKNOWN")
    def test_assistant_read_only_and_online_opt_in(self):
        e=self.engine().json()
        q=dict(question="Why does stale telemetry produce UNKNOWN?",event_id=e["event_id"])
        answer=self.client.post("/api/assistant",json=q).json()
        self.assertEqual(answer["mode"],"offline_extract")
        self.assertEqual(answer["context"]["rul_cycles"],44.5)
        self.assertTrue(answer["evidence"])
        self.assertEqual(self.store.get(e["event_id"]),e)
        with patch.dict(os.environ,{"SENTINELX_ALLOW_ONLINE":"0"}):
            self.assertEqual(self.client.post("/api/assistant",json={**q,"online":True}).status_code,403)
        self.assertEqual(self.client.post("/api/assistant",json={**q,"event_id":"missing"}).status_code,404)
    def test_engine_demo_real_fixture(self):
        rows=self.client.post("/api/demo/engine?count=3").json()
        self.assertEqual(len(rows),3)
        self.assertEqual([e["cycle"] for e in rows],[206,207,208])
        self.assertTrue(all(e["source"]=="development_replay" for e in rows))
        self.assertEqual(len(self.store.history()),3)
    def test_missing_battery_archive(self):
        with tempfile.TemporaryDirectory() as tmp, patch("src.v2.app.service.ROOT",Path(tmp)):
            self.assertEqual(self.client.post("/api/demo/battery").status_code,404)
    def test_database_run_isolation(self):
        old=self.engine().json()
        self.service.run_id="another-run"
        new=self.engine().json()
        self.assertEqual(self.client.get("/api/history?current_run=true").json(),[new])
        self.assertEqual(len(self.store.history()),2)
        self.assertEqual(self.store.get(old["event_id"]),old)

if __name__=="__main__":unittest.main()
