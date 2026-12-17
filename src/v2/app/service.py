"""Coordinate frozen predictors, deterministic diagnostics, history and local replay."""
from __future__ import annotations
from collections import OrderedDict
import hashlib
import json
import math
import threading
import time
from pathlib import Path
from uuid import uuid4

from src.v2.battery.diagnostics import BatteryDiagnostic
from src.v2.rag.assistant import DiagnosticAssistant
ROOT=Path(__file__).resolve().parents[3]

class StorageError(RuntimeError): pass

def battery_features(cycle,t,v,i):
    from src.v2.battery.features import extract
    import numpy as np
    features=extract(cycle,t,v,i)
    early=np.asarray(t)<=600
    if not 0.95<=float(np.median(-np.asarray(i)[early]))<=1.25 or features["voltage_start"]<3.5:
        raise ValueError("outside_training_protocol")
    return features

class MonitoringService:
    def __init__(self,store,engine,battery,assistant=None,clock=time.time):
        self.store=store
        self.engine=engine
        self.battery=battery
        self.assistant=assistant or DiagnosticAssistant()
        self.clock=clock
        self.run_id=str(uuid4())
        # Single-process state. Serialize mutation and persistence.
        self.lock=threading.RLock()
        self.battery_states=OrderedDict()
        self.battery_timestamps={}
        self.max_batteries=64

    def close(self):
        if self.engine is not None:
            self.engine.anomaly_scorer.close()

    def _save(self,event,telemetry):
        try:
            return self.store.append(event,telemetry)
        except Exception as exc:
            # A failed transaction may have followed state mutation. Reset
            # that domain's volatile state rather than claim continuity.
            if event["domain"]=="engine" and self.engine is not None:
                self.engine.reset_all()
            elif event["domain"]=="battery":
                self.battery_states.clear();self.battery_timestamps.clear()
            raise StorageError("Event history unavailable; diagnostic state reset") from exc

    def _base(self,domain,asset,cycle,observed_at,source):
        return {"run_id":self.run_id,"domain":domain,"asset_id":asset,
                "cycle":cycle,"observed_at":observed_at,"received_at":self.clock(),
                "source":source,"state":"UNKNOWN","disposition":"UNAVAILABLE","value":None,
                "unit":"cycles" if domain=="engine" else "SOH %",
                "reason_codes":[],"anomaly_available":None,"is_anomaly":None}

    def ingest_engine(self,body,source="submitted"):
        from src.v2.telemetry import TelemetryEvent
        with self.lock:
            ts=body.get("observed_at")
            if ts is None:ts=self.clock()
            event=self._base("engine",body["asset_id"],body["cycle"],ts,source)
            if self.engine is None:
                event["reason_codes"]=["ENGINE_MODEL_UNAVAILABLE"]
            else:
                raw=self.engine.process_event(TelemetryEvent(
                    fleet_id=source,asset_id=body["asset_id"],dataset_id="FD001",
                    cycle=body["cycle"],timestamp=ts,settings=body["settings"],sensors=body["sensors"],
                    timestamp_source="replay_clock" if source=="development_replay" else "submitted_or_received"
                )).to_dict()
                event.update(state=raw["current_state"],disposition=raw["disposition"],
                    value=raw["rul_cycles"],reason_codes=raw["reason_codes"],
                    anomaly_available=raw["anomaly_available"],is_anomaly=raw["is_anomaly"],
                    processing_ms=raw["total_processing_ms"],range_warning_count=raw["range_warning_count"])
            return self._save(event,body)

    def _battery_state(self,key):
        if key not in self.battery_states:
            if len(self.battery_states)>=self.max_batteries:
                old,_=self.battery_states.popitem(last=False)
                self.battery_timestamps.pop(old,None)
            self.battery_states[key]=BatteryDiagnostic()
        self.battery_states.move_to_end(key)
        return self.battery_states[key]

    def ingest_battery(self,body,source="submitted"):
        with self.lock:
            start=time.perf_counter_ns()
            ts=body.get("observed_at")
            if ts is None:ts=self.clock()
            event=self._base("battery",body["asset_id"],body["cycle"],ts,source)
            key=(source,body["asset_id"])
            fsm=self._battery_state(key)
            cycle=body["cycle"]
            prior=self.battery_timestamps.get(key)
            if cycle<=fsm.last_cycle or (prior is not None and ts<=prior):
                event.update(state=fsm.state,disposition="REJECTED_ORDER_OR_DUPLICATE",
                             reason_codes=["DUPLICATE_OR_OUT_OF_ORDER"])
            elif ts>self.clock()+5 or ts<self.clock()-30:
                # Reject stale/future evidence without advancing cycle or timestamp.
                fsm.state="UNKNOWN";fsm.candidate=None;fsm.count=0
                event.update(disposition="REJECTED_TIMESTAMP",reason_codes=["STALE_OR_FUTURE_TELEMETRY"])
            else:
                value=None
                failure=None
                if self.battery is None:
                    failure="BATTERY_MODEL_UNAVAILABLE"
                else:
                    try:
                        battery_features(cycle,body["time_seconds"],body["voltage"],body["current"])
                        value=self.battery.predict(cycle,body["time_seconds"],body["voltage"],body["current"])
                        if not math.isfinite(value) or not 0<=value<=130:
                            value=None;failure="IMPLAUSIBLE_SOH"
                    except Exception:
                        failure="BATTERY_INFERENCE_OR_INPUT_FAILED"
                before=fsm.last_cycle
                raw=fsm.update(cycle,value)
                self.battery_timestamps[key]=ts
                codes=([failure] if failure else [])+[raw["reason"]]
                if before and cycle!=before+1:codes.append("CYCLE_GAP_RESET")
                event.update(state=raw["state"],disposition="ACCEPTED" if value is not None else "UNKNOWN_EVIDENCE",
                             value=value,reason_codes=codes)
            event["processing_ms"]=(time.perf_counter_ns()-start)/1e6
            return self._save(event,body)

    def replay_engine(self,count=12):
        records=json.loads((ROOT/"reports/v2/stage4a/dev_replay_fixture.json").read_text())["records"]
        # Use the late-life development fixture, not the official test set.
        records=[r for r in records if r["source_unit"]==5][:count]
        asset="engine-dev-"+uuid4().hex[:8]
        return [self.ingest_engine({"asset_id":asset,"cycle":r["cycle"],
                    "settings":{k:v for k,v in r.items() if k.startswith("setting_")},
                    "sensors":{k:v for k,v in r.items() if k.startswith("sensor_")}},
                    "development_replay") for r in records]

    def replay_battery(self,count=12):
        from .battery_replay import prepare, choose_consecutive
        # The original parser reconciles overlapping exports before assigning
        # global cycle indices. Replay only real observed early windows.
        windows=choose_consecutive(prepare(ROOT/"data/calce_cs2"),count)
        asset="battery-dev-"+uuid4().hex[:8]
        return [self.ingest_battery({"asset_id":asset,**row},
                    "development_replay") for row in windows]

    def ask(self,question,event_id=None,online=False):
        event=self.store.get(event_id) if event_id else None
        if event_id and event is None:raise KeyError(event_id)
        context=None
        if event:
            field="rul_cycles" if event["domain"]=="engine" else "soh_pct"
            context={"domain":event["domain"],"state":event["state"],field:event["value"]}
        if online:
            from src.v2.rag.provider import GeminiProvider
            try:
                assistant=DiagnosticAssistant(provider=GeminiProvider.from_env())
            except ValueError:
                answer=self.assistant.ask(question,event=context)
                answer["warning"]="online_provider_not_configured"
                return answer
            return assistant.ask(question,event=context)
        return self.assistant.ask(question,event=context)

def load_service(store):
    """Verify frozen artifacts before loading; degraded domains stay UNKNOWN."""
    import logging
    engine=None;battery=None
    anomaly=None
    try:
        from src.v2.edge_cli import verify_artifact_checksums, DEFAULT_ONNX_PATH, DEFAULT_PREPROC_PATH
        from src.v2.edge_runtime import EdgeOnnxRulPredictor
        from src.v2.anomaly_adapter import PersistentBridgeAnomalyScorer, SensorRangeValidator
        from src.v2.diagnostics import DiagnosticEngine, DiagnosticConfig
        verify_artifact_checksums()
        predictor=EdgeOnnxRulPredictor(DEFAULT_ONNX_PATH,DEFAULT_PREPROC_PATH,
                                      intra_op_num_threads=1,inter_op_num_threads=1)
        anomaly=PersistentBridgeAnomalyScorer()
        engine=DiagnosticEngine(predictor,anomaly,SensorRangeValidator(),DiagnosticConfig.from_json())
    except Exception as exc:
        if anomaly is not None:anomaly.close()
        logging.warning("Engine runtime unavailable: %s",type(exc).__name__)
    try:
        from src.v2.battery.edge_runtime import BatteryPredictor
        directory=ROOT/"models/v2/stage4b"
        manifest=json.loads((directory/"selection_manifest.json").read_text())
        for name in ("battery_mlp_fp32.onnx","battery_preprocessor.json"):
            if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=manifest["sha256"][name]:
                raise ValueError("Battery artifact mismatch")
        battery=BatteryPredictor(directory)
    except Exception as exc:
        logging.warning("Battery runtime unavailable: %s",type(exc).__name__)
    return MonitoringService(store,engine,battery)
