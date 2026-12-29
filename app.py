"""Local Streamlit interface for the fictional Acme policy corpus."""
from html import escape

import streamlit as st
import requests
import re

st.set_page_config(page_title="Acme | Benefits advisor", page_icon="🔎", layout="wide")
import rag

st.html("""
<style>
.block-container {max-width:1080px;padding-top:3.5rem}
.eyebrow {color:#118379;font-size:.78rem;font-weight:700;letter-spacing:.13em}
.result {border-left:4px solid #159488;background:#1594880c;padding:16px 22px;
         border-radius:4px 12px 12px 4px;margin:8px 0 14px;line-height:1.65}
.result small {display:block;color:#118379;font-weight:600}
</style>
<div class="eyebrow">ACME BENEFITS &nbsp; / &nbsp; 2027 PLAN YEAR</div>
""")
st.title("Retirement & benefits advisor")
st.caption("Fictional training policies · Use sample questions only. OpenRouter embeds your question and, when configured, receives the top five passages for chat.")
history = st.session_state.setdefault("answers", [])


configured = rag.chat_model()
override = ""
if not configured or configured.startswith("REPLACE"):
    override = st.sidebar.text_input("Course-approved chat model ID", placeholder="provider/model",
                                     help="For this session only. Never enter your API key.").strip()
    if not override:
        st.sidebar.info("Search works now. Add the approved model ID here or in .env to generate answers.")
    elif not re.fullmatch(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.:-]+", override):
        st.sidebar.error("Enter a model ID in provider/model format.")
        override = ""


def search(question):
    question = question.strip()
    if not rag.tokens(question):
        st.warning("Enter a question with at least one word.")
        return
    try:
        with st.spinner("Retrieving policies and checking citations…"):
            result = rag.app.invoke({"question": question, "model_override": override})
    except requests.RequestException:
        st.error("Embedding request failed. Check your OpenRouter connection and credits, then retry.")
        return
    history.append(result)
    st.session_state.record = len(history) - 1


def passage(row):
    lines = row["text"].splitlines()
    st.html(f'<div class="result"><small>#{row["rank"]} &nbsp; {escape(row["id"])}</small>'
            f'<strong>{escape(lines[1])}</strong><br>{escape(" ".join(lines[2:]))}</div>')


from scenarios import panel

from evaluation_panel import panel as evaluation_panel

ask, inspect, compare, evaluation = st.tabs(["Ask a question", "Retrieval trace", "Scenario calculator", "Evaluation"])
with evaluation:
    evaluation_panel()
with compare:
    panel(rag.trace_retrieval)
with ask:
    with st.form("ask", clear_on_submit=True):
        question = st.text_input("Your question", placeholder="When can I start contributing?", max_chars=500)
        submitted = st.form_submit_button("Ask advisor", type="primary")
    if submitted:
        search(question)
    examples = {"QLE deadline": "What is the QLE deadline?",
                "Employer match": "How much free money does my employer put into retirement?",
                "Eligibility": "When am I eligible to contribute?"}
    for col, (label, prompt) in zip(st.columns(3), examples.items()):
        if col.button(label, width="stretch"):
            search(prompt)

if not history:
    with inspect:
        st.info("Search in Ask a question first. This tab will show the rankings and source text for that search.")
    st.stop()

# One shared selection keeps both tabs on the same saved search.
with st.sidebar:
    st.subheader("Session history")
    selected = st.radio("Question shown in both tabs", list(reversed(range(len(history)))),
                        format_func=lambda i: f"{i+1}. {history[i]['question']}", key="record")
    if st.button("Clear history"):
        history.clear()
        del st.session_state.record
        st.rerun()
result = history[selected]
trace = result["trace"]
claims = result["candidate"]["claims"] if result["valid"] else []
cited = {claim["source_id"] for claim in claims}
with ask:
    st.divider()
    st.subheader(trace["question"])
    if claims:
        for claim in claims:
            st.text(claim["claim"])
            st.caption("Source · " + claim["source_id"])
            st.text(claim["quote"])
        st.caption("Source IDs and quotations checked. Review the evidence for meaning.")
    else:
        st.warning(result["answer"])
        st.text(result["reason"])
        with st.expander("Related search results · These are not verified answers"):
            for row in trace["selected"][:2]:
                passage(row)
    st.caption("Open Retrieval trace to compare rankings. Select a previous question in the sidebar to replay it.")

with inspect:
    st.subheader(trace["question"])
    st.caption(f"Saved search #{selected+1} · Index {trace['index']} · {trace['total_ms']} ms retrieval · No extra API calls on replay")
    outcome = "Respond" if claims else "Abstain"
    st.caption(f"Retrieve → Generate → Validate → {outcome}")
    if not claims:
        st.text(result["reason"])
    st.markdown("#### 1 · Search by meaning and keywords")
    st.write(f"OpenRouter embedded the question with `{trace['model']}`. Qdrant ranked chunks by cosine similarity "
             f"({trace['dense_ms']} ms including embedding). BM25 scored the following search terms locally.")
    st.code("  ".join(trace["terms"]), language=None)
    st.markdown("#### 2 · Combine the rankings")
    st.caption("Each ranking contributes 1 / (60 + rank). A missing rank adds zero. Higher totals win, with ties settled by numeric chunk ID. RRF is a ranking score, not a probability.")
    table = []
    for row in trace["rows"]:
        status = "Cited" if row["id"] in cited else "Top 5" if row in trace["selected"] else "Outside top 5"
        table.append({"Rank": row["rank"], "Chunk": row["id"], "Dense #": row["dense"],
                      "Cosine": row["cosine"], "BM25 #": row["sparse"], "BM25": row["bm25"],
                      "RRF": row["rrf"], "Result": status})
    st.dataframe(table, hide_index=True, column_config={
        "RRF": st.column_config.NumberColumn(format="%.7f"),
        "Cosine": st.column_config.NumberColumn(format="%.4f"),
        "BM25": st.column_config.NumberColumn(format="%.4f")})
    st.markdown("#### 3 · Inspect the source evidence")
    st.write("The retriever keeps five chunks. Expand any candidate to see its score and full text.")
    for row in trace["rows"]:
        with st.expander(f"{row['rank']}. {row['source']} · {row['rrf']:.7f}", expanded=row["rank"]==1):
            parts = [f"1/({trace['constant']} + {rank})" if rank else "0" for rank in (row["dense"], row["sparse"])]
            st.code(f"Dense + BM25 = {' + '.join(parts)} = {row['rrf']:.7f}", language=None)
            overlap = sorted(set(trace["terms"]).intersection(rag.tokens(row["text"])))
            st.caption("Matching terms · " + (", ".join(overlap) or "None"))
            st.text(row["text"])

    st.markdown("#### 4 · Generate an answer")
    if "messages" in result:
        st.text(f'{result["model"]} · {result["generation_ms"]} ms')
        with st.expander("Exact prompt and retrieved context sent to OpenRouter"):
            for message in result["messages"]:
                st.caption(message["role"])
                st.code(message["content"], language=None, wrap_lines=True)
    else:
        st.caption("No chat request was sent.")
    st.markdown("#### 5 · Check citations and decide")
    if claims:
        st.success(f"Respond · {len(claims)} claim(s) passed source and exact quote checks.")
        st.text(result["answer"])
    else:
        st.warning("Abstain · " + result["reason"])
    st.caption("Each claim needs a retrieved source ID and at least 15 characters of exact evidence. This check cannot establish whether the quote supports the interpretation.")
