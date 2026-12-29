"""Fictional Acme 2027 v1 scenarios. No employee inputs go to retrieval."""
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from typing import TypedDict

from langgraph.graph import START, END, StateGraph

ROOT = Path(__file__).resolve().parent
CENT = Decimal("0.01")
# Pin the exact policies reviewed for these formulas, including their metadata.
REVIEWED = {
    "R01_match": "47aadb7dd7b7af10ce530ae6ee203fc5f9e62bcc934df3c7c47c22dd537d1872",
    "R02_eligibility": "ce01be0c5ba677fc4407fc52a997df5a6dadf70a1732d363e166eb6ab2313473",
    "B01_health": "6e05e34ae594d5ef95a4568a20b5f9d81e0677ff93faf6f0126ceaff7611c6a3",
}
POLICIES = {
    "retirement": (("R01_match", "R02_eligibility"),
                   "Employer match formula, maximum match and eligibility after 90 days of service"),
    "health": (("B01_health",), "Employee-only PPO HDHP premiums deductibles and HSA contribution"),
}


def inputs(salary, rate_percent):
    try:
        pay, rate = Decimal(str(salary)), Decimal(str(rate_percent))
    except InvalidOperation as exc:
        raise ValueError("Enter numeric pay and rates.") from exc
    if not pay.is_finite() or not rate.is_finite() or pay < 0 or not 0 <= rate <= 100:
        raise ValueError("Use nonnegative pay and a percentage from 0 to 100.")
    return pay, rate


def employee_deferral(salary, rate_percent):
    pay, rate = inputs(salary, rate_percent)
    return (pay * rate / 100).quantize(CENT)


def employer_match(salary, rate_percent, eligible=True):
    pay, rate = inputs(salary, rate_percent)
    if type(eligible) is not bool:
        raise ValueError("Confirm match eligibility.")
    matched = min(rate, 3) + min(max(rate - 3, 0), 2) * Decimal("0.5")
    return (pay * matched / 100 if eligible else Decimal(0)).quantize(CENT)


def verify(kind, context):
    sources = {c["id"]: c for c in context}
    for stem in POLICIES[kind][0]:
        item = sources.get(stem + "#1")
        filename = stem + ".md"
        active = (ROOT / "corpus" / filename).read_text(encoding="utf-8").strip()
        if (not item or item["source"] != filename or item["year"] != 2027
                or item["text"] != active or sha256(active.encode()).hexdigest() != REVIEWED[stem]):
            raise ValueError(f"Cannot verify {filename} against the reviewed 2027 v1 policy. Check the index and formula.")


class Scenario(TypedDict, total=False):
    kind: str
    values: dict
    trace: dict
    context: list
    comparison: list


def validate(state):
    kind, v = state["kind"], state["values"]
    if type(v.get("eligible")) is not bool:
        raise ValueError("Confirm eligibility for this scenario.")
    if kind == "health":
        if v.get("coverage") != "employee-only":
            raise ValueError("The policy supports employee-only coverage.")
    elif kind == "retirement":
        for rate in ("current", "test"):
            inputs(v["pay"], v[rate])
    else:
        raise ValueError("Unknown scenario.")
    verify(kind, state["context"])
    return {}


def calculate(state):
    v = state["values"]
    if state["kind"] == "health":
        rows = [("Annual premium", 2400, 1200), ("Annual deductible", 1000, 2500),
                ("Out-of-pocket maximum", 5000, 5000),
                ("Employer HSA deposit", 0, 600 if v["eligible"] else 0)]
    else:
        def amounts(rate):
            return employee_deferral(v["pay"], rate), employer_match(v["pay"], rate, v["eligible"])
        a, b = amounts(v["current"]), amounts(v["test"])
        rows = [("Employee deferral", a[0], b[0]), ("Employer match", a[1], b[1]),
                ("Total contributions", sum(a), sum(b))]
    return {"comparison": [(label, a, b, b - a) for label, a, b in rows]}


def scenario_graph(search):
    def retrieve(state):
        trace = search(POLICIES[state["kind"]][1])
        return {"trace": trace, "context": [r["chunk"] for r in trace["selected"]]}

    graph = StateGraph(Scenario)
    graph.add_node("retrieve", retrieve)
    graph.add_node("validate", validate)
    graph.add_node("calculate", calculate)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "validate")
    graph.add_edge("validate", "calculate")
    graph.add_edge("calculate", END)
    return graph.compile()
