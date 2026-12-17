"""Regression coverage for replay provenance and context-bound assistant."""
from datetime import datetime,timedelta
from pathlib import Path
import json
import tempfile
import unittest
import zipfile
from unittest.mock import patch
from src.v2.app.battery_replay import prepare, choose_consecutive
from src.v2.rag.assistant import DiagnosticAssistant
from src.v2.app.service import MonitoringService
from src.v2.app.store import EventStore
from tests.v2.test_stage4b_battery import workbook
from tests.v2.test_stage6_app import FakeBattery

class PolishTests(unittest.TestCase):
    def test_replay_cache_is_chronological_label_free_and_deduplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            start=datetime(2020,1,1)
            with zipfile.ZipFile(p/"CS2_35.zip","w") as z:
                for j in reversed(range(5)):
                    z.writestr(f"export_{j}.xlsx",workbook(start+timedelta(days=j),1.1))
                z.writestr("repeat.xlsx",workbook(start,1.1))
            rows=prepare(p)
            self.assertEqual([r["cycle"] for r in rows],list(range(1,6)))
            for r in rows:
                self.assertEqual(set(r),{"cycle","time_seconds","voltage","current"})
                self.assertLessEqual(max(r["time_seconds"]),600)
            with patch("src.v2.app.battery_replay.parse_archive",side_effect=AssertionError("cache miss")):
                self.assertEqual(prepare(p),rows)
            self.assertEqual([r["cycle"] for r in choose_consecutive(rows,3)],[3,4,5])
            self.assertNotIn("soh_pct",(p/"CS2_35.replay.json").read_text())
    def test_gaps_are_not_fabricated(self):
        rows=[{"cycle":i} for i in [1,2,3,7,8,10]]
        self.assertEqual([r["cycle"] for r in choose_consecutive(rows,4)],[1,2,3])
        self.assertEqual([r["cycle"] for r in choose_consecutive(rows,2)],[7,8])
    def test_battery_context_retrieves_battery_only(self):
        r=DiagnosticAssistant().ask("Why does stale telemetry produce UNKNOWN?",
                                    {"domain":"battery","state":"UNKNOWN","soh_pct":85.0})
        self.assertFalse(r["abstained"])
        self.assertIn("battery-unknown",[e["id"] for e in r["evidence"]])
        self.assertTrue(all(e["id"].startswith("battery-") for e in r["evidence"]))
    def test_engine_context_retrieves_engine_only(self):
        r=DiagnosticAssistant().ask("Why does stale telemetry produce UNKNOWN?",
                                    {"domain":"engine","state":"UNKNOWN"})
        self.assertIn("engine-unknown",[e["id"] for e in r["evidence"]])
        self.assertTrue(all(e["id"].startswith("engine-") for e in r["evidence"]))
    def test_replay_preserves_cycle_numbers_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            store=EventStore(sqlite_path=Path(tmp)/"history.db");store.initialize()
            clock=iter(range(1000,2000))
            s=MonitoringService(store,None,FakeBattery(),clock=lambda:next(clock)/10)
            rows=[{"cycle":j,"time_seconds":list(range(0,601,30)),
                   "voltage":[4.0-j*0.015 for j in range(21)],"current":[-1.1]*21}
                  for j in range(45,48)]
            with patch("src.v2.app.battery_replay.prepare",return_value=rows):
                events=s.replay_battery(3)
            self.assertEqual([e["cycle"] for e in events],[45,46,47])
            self.assertEqual([e["state"] for e in events],["UNKNOWN","WATCH","WATCH"])
            self.assertEqual(len(store.history()),3)

if __name__=="__main__":unittest.main()
