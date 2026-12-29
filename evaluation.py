"""Offline scoring of saved runs. Semantic judgments are separate from exact matches."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
MODES = ("dense", "sparse", "hybrid")


def recall(row, mode):
    wanted = set(row["gold"])
    found = {x.split("#")[0] for x in row["rankings"][mode]}
    return len(wanted & found) / len(wanted) if wanted else None


def exact(row, claim):
    sources = {s["id"]: s["text"] for s in row["context"]}
    return (claim["source_id"] in row["rankings"]["hybrid"]
            and len(claim["quote"].strip()) >= 15
            and claim["quote"] in sources.get(claim["source_id"], ""))


def calculator_checks():
    from calculator import scenario_graph, REVIEWED
    docs = [{"chunk": dict(id=s+"#1", source=s+".md", year=2027,
                           text=(ROOT/"corpus"/(s+".md")).read_text().strip())} for s in REVIEWED]
    graph = scenario_graph(lambda _: {"selected": docs})
    with (ROOT/"employees.csv").open() as f:
        records = list(csv.DictReader(f))
    expected = [(2400,4000,2400,3200),(3000,4200,2400,2400),(1000,2500,0,0),
                (4800,6000,4200,4800),(0,2700,0,2700)]
    checks = {}
    for r, (a,b,c,d) in zip(records, expected, strict=True):
        values = dict(pay=r["eligible_pay"], current=r["current_deferral_pct"],
                      test=r["test_deferral_pct"], eligible=r["match_eligible"]=="true")
        rows = graph.invoke(dict(kind="retirement", values=values))["comparison"]
        checks[r["employee_id"]] = [x[1:] for x in rows] == [
            (a,b,b-a),(c,d,d-c),(a+c,b+d,b+d-a-c)]
    for eligible in (True, False):
        values = dict(coverage="employee-only", eligible=eligible)
        rows = graph.invoke(dict(kind="health", values=values))["comparison"]
        hsa = 600 if eligible else 0
        checks[f"HSA eligible {eligible}"] = [x[1:] for x in rows] == [
            (2400,1200,-1200),(1000,2500,1500),(5000,5000,0),(0,hsa,hsa)]
    return checks


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_run(folder):
    rows = [json.loads(line) for line in (folder/"results.jsonl").read_text().splitlines()]
    cases = [json.loads(line) for line in (folder/"test.jsonl").read_text().splitlines()]
    if len(rows) != 25 or [{k:r[k] for k in case} for r,case in zip(rows,cases,strict=True)] != cases:
        raise ValueError("Incomplete or mismatched evaluation")
    answerable = [r for r in rows if r["answerable"]]
    negative = [r for r in rows if not r["answerable"]]
    claims = [(r,c) for r in rows for c in r["claims"]]
    summary = dict(model=rows[0]["model"], index=rows[0]["index"], fixture=rows[0]["fixture"],
                   count=len(rows), answerable=len(answerable), negatives=len(negative),
                   recall={m:mean(recall(r,m) for r in answerable) for m in MODES},
                   p95_ms=sorted(r["total_ms"] for r in rows)[math.ceil(.95*len(rows))-1],
                   retrieval_ms=mean(r["retrieval_ms"] for r in rows),
                   false_refusals=[r["id"] for r in answerable if r["refused"]],
                   correct_refusals=sum(r["refused"] and not r["reason"].startswith(("Chat request", "The model did not", "Set CHAT_MODEL", "Claim ")) for r in negative),
                   exact=sum(exact(r,c) for r,c in claims), claims=len(claims),
                   calculations=calculator_checks())
    reviews = folder/"review.json"
    labels = json.loads(reviews.read_text()) if reviews.exists() else {}
    report = []
    for r in rows:
        grade = labels.get("cases",{}).get(str(r["id"]),{})
        report.append(dict(id=r["id"],split=r["split"],question=r["question"],expected=r["expected"],
            gold=" ".join(r["gold"]),**{m:" ".join(r["rankings"][m]) for m in MODES},
            answer=r["answer"],claim_count=len(r["claims"]),supported_claims=grade.get("supported"),
            correct_citations=grade.get("citations"),fully_addressed=grade.get("addressed"),
            refusal_expected=not r["answerable"],refusal_actual=r["refused"],reason=r["reason"],
            retrieval_ms=r["retrieval_ms"],total_ms=r["total_ms"],model=r["model"],index=r["index"],
            reviewer=labels.get("reviewer",""),notes=grade.get("notes","")))
    if labels:
        for r in report:
            if not (0 <= r["supported_claims"] <= r["claim_count"] and
                    0 <= r["correct_citations"] <= r["claim_count"]):
                raise ValueError("Invalid review counts")
        summary.update(reviewer=labels["reviewer"], supported=sum(r["supported_claims"] for r in report),
                       citations=sum(r["correct_citations"] for r in report),
                       addressed=sum(bool(r["fully_addressed"]) and not r["refusal_expected"]
                                     and not r["refusal_actual"] for r in report))
    write_csv(folder/"report.csv",report)
    (folder/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


if __name__ == "__main__":
    import sys
    print(summarize_run(Path(sys.argv[1])))
