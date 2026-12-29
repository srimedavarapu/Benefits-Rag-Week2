# Retirement Plan Optimization & Employee Benefits Advisor

[Course brief](https://chatgpt.com/space/page_e3656caf2460819189eb7e15eba93851)

All eight Acme Benefits policies are fictional. Run from this folder with Python 3.11.

```sh
source .venv/bin/activate
python rag.py --check
```

This checks the corpus and BM25 retrieval without OpenRouter. The tokenizer may download its vocabulary on first use.

Set OPENROUTER_API_KEY and your course-approved CHAT_MODEL slug in .env. Keep the key private.
For Streamlit you can also enter the model ID in the sidebar when CHAT_MODEL is unset.

Run one interface at a time because local Qdrant holds an exclusive file lock.

- `streamlit run app.py --server.address 127.0.0.1 --server.port 8502` opens the advisor and retrieval trace.
- `python rag.py` starts interactive chat. Enter quit to exit.
- `python rag.py --demo` runs the original three search comparisons.
- `python -m unittest test_workflow` runs workflow tests with simulated responses.

Use fictional questions only. Embedding sends the query and, on index rebuild, policy text to OpenRouter.
Generation sends the question and top five passages. Calls may use course credits.
History is session-only. Replay does not call the model. LangGraph checks every claim for
a retrieved source ID and an exact quote of at least 15 characters. Review the quote yourself
to confirm its meaning. If generation is unavailable or validation fails, the app withholds
the answer and explains why. Conversation history is not sent as model context.

## Step 6 · Scenario calculator

Open Scenario calculator, choose a fictional example, edit its assumptions and click Compare scenarios.
The separate LangGraph workflow sends a fixed policy query for embedding. Pay and elections
stay local. The calculator checks retrieved passages against the reviewed 2027 v1 text and
current corpus before computing annual amounts. Review formula changes before updating
the fingerprints in calculator.py. Run `python -m unittest test_calculator` offline.

## Step 7 · Evaluation

Open Evaluation for the saved baseline, CSV download, and question-level review. The panel reads saved files without sending the test questions again. The 25 synthetic cases in test.jsonl include 18 starter cases and seven holdouts. Keep the labels outside the corpus. The holdouts have now been evaluated, so use fresh unseen questions for future tuning checks.

With the Streamlit server stopped to release the local Qdrant lock, run `python eval_retrieval.py`. This uses OpenRouter credits. Each run gets its own folder under runs/. Only complete runs with summary.json appear in the app. For offline rescoring run `python evaluation.py runs/20261229-122544`. The calculator checks use local reviewed policy fixtures and the current calculator.

- Recall is averaged over the 17 answerable cases. Dense and BM25 orders come from the same trace as hybrid. Case 13 conservatively requires all three source documents. With just eight documents in the index, these results may overestimate retrieval performance on larger collections.
- Latency includes the graph from retrieval through response, excluding ingestion. The nearest-rank p95 is the 24th fastest of 25. Reported retrieval time is the combined search, not independent timings for each method.
- Strict refusal uses the graph's abstention path and excludes service errors. Case 22 acknowledged missing information but returned a claim, so it missed this strict test. The graph failed to abstain on case 16. See followup.txt for the separate regression test.
- AI review is provisional. For human review, read each returned claim against its quoted source and surrounding text in results.jsonl. Copy review.json before editing. Record supported and correctly cited claim counts, whether each answerable question was fully addressed, and notes. Update reviewer and rescore the run. The unit is one returned claim object. Exact matching alone cannot establish support.
- Prioritize separate retrieval for each topic on combined questions and inspect quote boundaries before reranking. The failed comparison in case 13 missed R01 and the validator rejected an inexact quote.
