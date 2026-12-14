"""Measure end-to-end live verdict coverage against independently annotated claims."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"backend"),str(ROOT)]
from training.prepare_review_index import records, original_url

LABELS = {"Supported":"Genuine","Refuted":"Fake","Not Enough Evidence":"Insufficient evidence",
          "Conflicting Evidence/Cherrypicking":"Conflicting evidence"}


def main():
    # This profile matches a lightweight local worker. External search pages can change.
    os.environ["CLAIMVEN_EVIDENCE_MODELS"]="off"
    os.environ["CLAIMVEN_RESEARCH_INDEX"]="0"
    from workbench import execute
    cases=records("dev")
    checked=[]
    for label in LABELS:
        relevant=[(i,r) for i,r in enumerate(cases) if r["label"]==label]
        checked.extend(sorted(relevant,key=lambda item:hashlib.sha256(item[1]["claim"].encode()).hexdigest())[:4])
    def run(item):
        i,row=item
        start=time.monotonic()
        report=execute("news",row["claim"],"",None,"","",True,False)
        evidence=report["evidence"]
        cited={original_url(a["source_url"]) for q in row["questions"] or [] for a in q["answers"] or [] if a["source_url"]}
        retrieved={source["url"] for source in evidence["items"] if source.get("link_status")=="retrieved"}
        return dict(dev_row=i,expected=LABELS[row["label"]],verdict=report["verdict"],
                    providers=[dict(provider=p["provider"],status=p["status"]) for p in evidence["providers"]],
                    pages_retrieved=len(retrieved),quoted_pages=sum(bool(s.get("comparison")) for s in evidence["items"]),
                    exact_gold_link_hit=bool(retrieved & cited),seconds=round(time.monotonic()-start,2))
    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs=list(pool.map(run,checked))
    total=len(outputs)
    binary=[r for r in outputs if r["verdict"] in ("Fake","Genuine")]
    summary=dict(n=total,exact_verdict_match=sum(r["verdict"]==r["expected"] for r in outputs)/total,
                 binary_decision_coverage=len(binary)/total,
                 binary_precision=(sum(r["verdict"]==r["expected"] for r in binary)/len(binary) if binary else None),
                 exact_gold_link_hit=sum(r["exact_gold_link_hit"] for r in outputs)/total,
                 returned_verdicts=dict(Counter(r["verdict"] for r in outputs)))
    (ROOT/"evaluation/live_verdict_trial.json").write_text(json.dumps(dict(
        ran_at_utc=datetime.now(timezone.utc).isoformat(),profile="Lightweight lexical worker, research index off",
        search_keys_configured={k:bool(os.getenv(k)) for k in ("FACT_CHECK_TOOLS_KEY","BRAVE_SEARCH_API_KEY")},
        scope="Four labeled AVeriTeC development examples per category. Exact-link matching can miss equivalent citations. Cherrypicking and review disagreement are distinct.",
        metrics=summary,outputs=outputs),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
