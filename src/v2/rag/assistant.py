"""Grounded extractive diagnostic answers. Never writes a diagnostic decision."""
from __future__ import annotations
import math
import time
from .retrieval import Retriever

DISCLAIMER=("Research prototype; not a fault confirmation, vehicle safety assessment, "
            "maintenance deadline or control instruction.")

def describe_event(event):
    if event is None:
        return None
    domain=event.get("domain")
    state=event.get("state")
    if domain not in ("engine","battery") or state not in ("NORMAL","WATCH","WARNING","CRITICAL","UNKNOWN"):
        raise ValueError("Invalid diagnostic context")
    # Only typed allowlisted fields. Context is read-only and is not
    # transmitted to the external service.
    out={"domain":domain,"state":state}
    metric="rul_cycles" if domain=="engine" else "soh_pct"
    value=event.get(metric)
    if value is not None:
        if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value):
            raise ValueError("Invalid context metric")
        out[metric]=value
    return out

class DiagnosticAssistant:
    def __init__(self,retriever=None,provider=None):
        self.provider=provider
        self.retriever=retriever or Retriever(provider=provider)

    def ask(self,question,event=None,k=3):
        started=time.perf_counter_ns()
        context=describe_event(event)
        matches, retrieval_mode, failure=self.retriever.search(question,k,domain=context["domain"] if context else None)
        selected=[p for p,_ in matches]
        mode="offline_extract"
        warning=failure
        if selected and self.provider is not None and self.provider.generation_model:
            try:
                ids=self.provider.select(question,selected)
                allowed={p.id:p for p in selected}
                if not isinstance(ids,list) or len(ids)>len(allowed) or any(
                    not isinstance(x,str) or x not in allowed for x in ids
                ) or len(set(ids))!=len(ids):
                    raise ValueError("Untrusted or duplicate citation IDs")
                selected=[allowed[x] for x in ids]
                mode="llm_evidence_selection"
            except Exception:
                warning="generation_unavailable" if not failure else failure+";generation_unavailable"
        evidence=[{"id":p.id,"title":p.title,"source":p.source,"text":p.text} for p in selected]
        answer="\n\n".join(f"{p.text} [{p.id}]" for p in selected) if selected else (
            "The diagnostic knowledge base does not contain sufficient evidence for this question.")
        return {"answer":answer,"evidence":evidence,"context":context,
                "mode":mode,"retrieval_mode":retrieval_mode,"warning":warning,
                "abstained":not bool(selected),"disclaimer":DISCLAIMER,
                "latency_ms":(time.perf_counter_ns()-started)/1e6}
