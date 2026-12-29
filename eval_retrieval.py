"""One live graph call per question. Derive all three rankings from the same trace."""
import json
import time
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run():
    import rag
    tests = (ROOT / "test.jsonl").read_bytes()
    cases = [json.loads(line) for line in tests.splitlines() if line]
    assert len(cases) == len({c["question"] for c in cases}) == 25
    assert all(set(c["gold"]) <= rag.APPROVED and bool(c["gold"]) == c["answerable"] for c in cases)
    model = rag.chat_model()
    if not model or model.startswith("REPLACE"):
        raise ValueError("Configure CHAT_MODEL before evaluation")
    target = ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S")
    target.mkdir(parents=True)
    (target / "test.jsonl").write_bytes(tests)
    with (target / "results.jsonl").open("w") as f:
        for case in cases:
            start = time.perf_counter()
            result = rag.app.invoke({"question": case["question"], "model_override": model})
            elapsed = round((time.perf_counter() - start) * 1000)
            trace = result["trace"]
            rankings = {"hybrid": [c["id"] for c in result["context"]]}
            for mode in ("dense", "sparse"):
                ordered = sorted((r for r in trace["rows"] if r[mode]), key=lambda r: r[mode])
                rankings[mode] = [r["id"] for r in ordered[:5]]
            row = dict(case, rankings=rankings, answer=result["answer"], refused=not result["valid"],
                       reason=result.get("reason", ""), claims=result["candidate"]["claims"] if result["valid"] else [],
                       context=result["context"], retrieval_ms=trace["total_ms"], total_ms=elapsed,
                       model=model, index=trace["index"], embedding=trace["model"],
                       fixture=hashlib.sha256(tests).hexdigest())
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(case["id"], elapsed, row["reason"] or "answered", flush=True)
    return target


if __name__ == "__main__":
    import rag
    try:
        target = run()
    finally:
        rag.client.close()
    from evaluation import summarize_run
    print(summarize_run(target))
