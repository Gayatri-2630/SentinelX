"""Run real-model integration checks with local data and the configured database."""
import json
from fastapi.testclient import TestClient
from .api import create_app
from .store import EventStore

def main():
    store=EventStore.from_env()
    def checked(response):
        if response.status_code!=200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text}")
        return response.json()
    with TestClient(create_app(store)) as client:
        health=checked(client.get("/api/health"))
        print("Runtime:",json.dumps(health),flush=True)
        assert health["database_ready"],"Database unavailable"
        assert health["engine_rul_ready"],"Engine model unavailable"
        assert health["battery_soh_ready"],"Battery model unavailable"
        assert health["engine_anomaly_ready"],"Legacy anomaly bridge unavailable"
        results={}
        for domain in ("engine","battery"):
            rows=checked(client.post(f"/api/demo/{domain}?count=6"))
            assert rows and all(r["value"] is not None for r in rows), f"{domain} predictions missing"
            if domain=="engine":
                assert all(r["anomaly_available"] for r in rows),"Anomaly scoring incomplete"
            assert len(store.history(domain,rows[0]["asset_id"]))==len(rows),"History count mismatch"
            reopened=EventStore.from_env()
            assert reopened.get(rows[-1]["event_id"])==rows[-1],"History persistence failed"
            results[domain]={"events":len(rows),"first_cycle":rows[0]["cycle"],
                "last_cycle":rows[-1]["cycle"],"last_value":rows[-1]["value"],
                "last_state":rows[-1]["state"],"unit":rows[-1]["unit"]}
        answer=checked(client.post("/api/assistant",json={
            "question":"Why does stale telemetry produce UNKNOWN?"}))
        assert answer["evidence"] and answer["mode"]=="offline_extract"
        print(json.dumps({"status":"passed","database":store.backend,
            "development_replay":results,"offline_assistant":answer["mode"],
            "evidence_ids":[e["id"] for e in answer["evidence"]]},indent=2))
if __name__=="__main__":main()
