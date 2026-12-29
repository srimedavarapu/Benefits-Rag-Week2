"""Display saved evaluations without making any provider calls."""
import json
from pathlib import Path
import streamlit as st


def panel():
    folders = sorted((Path(__file__).parent / "runs").glob("*/summary.json"), reverse=True)
    if not folders:
        st.info("Run python eval_retrieval.py to create an evaluation.")
        return
    st.subheader("Advisor evaluation")
    report = st.selectbox("Saved run", folders, format_func=lambda p: p.parent.name)
    summary = json.loads(report.read_text())
    folder = report.parent
    st.caption(f"{summary['count']} warm questions · {summary['model']} · Index {summary['index']} · {summary.get('reviewer','Semantic review pending')}")
    if (folder/"followup.txt").exists():
        st.info((folder/"followup.txt").read_text())
    cols = st.columns(3)
    for col, (name, value) in zip(cols,summary["recall"].items()):
        col.metric(name.capitalize()+" recall@5",f"{value:.1%}")
    st.caption("Mean share of required sources in the first five chunks across 17 answerable questions. Eight documents make this a small test.")
    metrics = []
    def score(name, hits, total, goal):
        if hits is None or not total:
            return
        metrics.append({"Measure":name, "Result":f"{hits}/{total} ({hits/total:.1%})",
                        "Target":f"≥ {goal:.0%}", "Status":"Met" if hits/total>=goal else "Missed"})
    score("Exact quotation and ID",summary["exact"],summary["claims"],.95)
    score("Faithfulness",summary.get("supported"),summary["claims"],.95)
    score("Correct citations",summary.get("citations"),summary["claims"],.95)
    score("Fully addressed",summary.get("addressed"),summary["answerable"],.90)
    score("Strict refusals",summary["correct_refusals"],summary["negatives"],.90)
    checks = summary["calculations"]
    score("Calculation scenarios",sum(checks.values()),len(checks),1)
    ms = summary["p95_ms"]
    metrics.append({"Measure":"p95 end to end","Result":f"{ms/1000:.3f} s","Target":"≤ 12 s","Status":"Met" if ms<=12000 else "Missed"})
    st.table(metrics)
    st.caption(f"Mean hybrid retrieval {summary['retrieval_ms']:.0f} ms · False refusals {len(summary['false_refusals'])} · Exact quotes can still be misapplied.")
    st.download_button("Download results CSV", (folder/"report.csv").read_bytes(), "benefits-evaluation.csv", "text/csv")
    rows = [json.loads(line) for line in (folder/"results.jsonl").read_text().splitlines()]
    review = folder/"review.json"
    grades = json.loads(review.read_text())["cases"] if review.exists() else {}
    st.subheader("Inspect a question")
    options = sorted(rows,key=lambda r: not grades.get(str(r["id"]),{}).get("notes"))
    selected = st.selectbox("Question", options, format_func=lambda r:f"{r['id']}. {r['question']}")
    grade = grades.get(str(selected["id"]),{})
    if grade.get("notes"):
        st.warning(grade["notes"])
    st.text("Expected · "+selected["expected"])
    st.caption("Recorded answer · "+selected["split"])
    st.text(selected["answer"])
    if selected["reason"]:
        st.text(selected["reason"])
    for mode, ids in selected["rankings"].items():
        st.text(mode.capitalize()+" · "+" → ".join(ids))
    with st.expander("Retrieved evidence"):
        for chunk in selected["context"]:
            st.caption(chunk["id"])
            st.text(chunk["text"])
