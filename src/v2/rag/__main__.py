"""Command line: offline by default; --online explicitly enables remote calls."""
import argparse
import json
from .assistant import DiagnosticAssistant
from .provider import GeminiProvider

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("question")
    p.add_argument("--online",action="store_true")
    a=p.parse_args()
    provider=None
    if a.online:
        try:
            provider=GeminiProvider.from_env()
        except ValueError:
            print("Online provider not configured; continuing offline.")
    result=DiagnosticAssistant(provider=provider).ask(a.question)
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
