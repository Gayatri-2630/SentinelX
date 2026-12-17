"""Development smoke benchmark, not a blind or independently labeled evaluation."""
import argparse
import json
import platform
from pathlib import Path
import statistics
import time
from .assistant import DiagnosticAssistant
from .provider import GeminiProvider
from .retrieval import ROOT

def run(assistant, questions):
    rows=[]
    for item in questions:
        result=assistant.ask(item["question"])
        actual=[e["id"] for e in result["evidence"]]
        expected=item["expected"]
        ranks=[i+1 for i,x in enumerate(actual) if x in expected]
        rows.append({**item,"retrieved":actual,"top1_hit":bool(ranks and ranks[0]==1),
                     "hit_at_3":bool(ranks),"rr":1/ranks[0] if ranks else 0,
                     "abstained":result["abstained"],"mode":result["mode"],
                     "retrieval_mode":result["retrieval_mode"],"warning":result["warning"],
                     "citation_valid":all(f"[{e['id']}]" in result["answer"] and e["text"] in result["answer"] for e in result["evidence"]),
                     "latency_ms":result["latency_ms"]})
    relevant=[r for r in rows if r["expected"]]
    irrelevant=[r for r in rows if not r["expected"]]
    return {"scope":"Author-created development smoke questions; extractive grounding and ID membership only, not independent semantic correctness or hallucination evaluation.",
            "platform":platform.platform(),"questions":len(rows),"in_scope":len(relevant),
            "top1_accuracy":statistics.mean(r["top1_hit"] for r in relevant),
            "hit_at_3":statistics.mean(r["hit_at_3"] for r in relevant),
            "mrr":statistics.mean(r["rr"] for r in relevant),
            "out_of_scope_abstentions":sum(r["abstained"] for r in irrelevant),
            "out_of_scope_total":len(irrelevant),
            "citation_valid_count":sum(r["citation_valid"] for r in rows),
            "latency_median_ms":statistics.median(r["latency_ms"] for r in rows),
            "details":rows}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online",action="store_true")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    provider=GeminiProvider.from_env() if args.online else None
    questions=json.loads(Path(__file__).with_name("questions.json").read_text(encoding="utf-8"))
    result=run(DiagnosticAssistant(provider=provider),questions)
    output=args.output or ROOT/"reports/v2/stage5"/("online_smoke.json" if args.online else "offline_smoke.json")
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="details"},indent=2))

if __name__=="__main__":
    main()
