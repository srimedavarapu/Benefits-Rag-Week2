import csv

import requests
import streamlit as st

from calculator import POLICIES, ROOT, scenario_graph, verify


def money(value):
    return f"{'−' if value < 0 else ''}${abs(value):,.2f}"


def panel(search):
    st.subheader("Compare annual scenarios")
    st.caption("Fictional 2027 plan · Educational estimates only. Pay and elections stay local. No changes are submitted.")
    with (ROOT / "employees.csv").open() as file:
        people = {row["employee_id"]: row for row in csv.DictReader(file)}
    left, right = st.columns(2)
    mode = left.radio("Comparison", ["Retirement", "Health"], horizontal=True)
    kind = mode.lower()
    example = right.selectbox("Fictional starting example", list(people))
    person = people[example]
    if kind == "retirement":
        st.caption("Assume full-time employment and the same match eligibility for the whole year. The match starts after 90 days of service. Partial years and vesting are excluded.")
        a, b, c = st.columns(3)
        pay = a.number_input("Annual eligible pay ($)", 0.0, value=float(person["eligible_pay"]),
                             step=1000.0, key="pay"+example)
        current = b.number_input("Current deferral (%)", 0.0, 100.0, float(person["current_deferral_pct"]),
                                 step=0.5, key="current"+example)
        test = c.number_input("Proposed deferral (%)", 0.0, 100.0, float(person["test_deferral_pct"]),
                              step=0.5, key="test"+example)
        eligible = st.checkbox("Eligible for matching throughout the year", person["match_eligible"] == "true",
                               key="eligible"+example)
        values = dict(pay=pay, current=current, test=test, eligible=eligible)
        columns = (f"Current ({current:g}%)", f"Proposed ({test:g}%)", "Change")
    else:
        st.caption(f"Example enrollment · {person['health_plan']} · Each column assumes enrollment in that plan.")
        coverage = st.radio("Coverage", ["Employee only", "Other coverage"], horizontal=True)
        if coverage != "Employee only":
            st.warning("B01 provides employee-only rates. Other coverage cannot be compared.")
            return
        status = st.radio("Eligible for the employer HSA deposit if enrolled in HDHP?",
                          ["Yes", "No"], index=None, horizontal=True, key="hsa"+example)
        if status is None:
            return
        values = dict(coverage="employee-only", eligible=status == "Yes")
        columns = ("PPO", "HDHP", "HDHP − PPO")

    if st.button("Compare scenarios", type="primary"):
        st.session_state.pop("scenario", None)
        try:
            with st.spinner("Retrieving and verifying the plan rules…"):
                st.session_state.scenario = scenario_graph(search).invoke(dict(kind=kind, values=values))
        except requests.RequestException:
            st.error("Policy search unavailable. Retry when OpenRouter is connected.")
        except (ValueError, OSError) as exc:
            st.warning(str(exc))
    result = st.session_state.get("scenario")
    if not result or result["kind"] != kind or result["values"] != values:
        return
    try:
        verify(kind, result["context"])
    except (ValueError, OSError):
        st.warning("The policy changed or is unavailable. Review the source before recalculating.")
        return
    st.table([{"Annual amount": label, **dict(zip(columns, map(money, amounts)))}
              for label, *amounts in result["comparison"]])
    if kind == "retirement":
        st.caption("R01_match · 100% of the first 3% of pay plus 50% of the next 2%, capped at 4% of pay. R02_eligibility · 90-day waiting period. No taxes or statutory limits modeled.")
    else:
        st.caption("B01_health · Only eligible HDHP enrollees receive the employer HSA deposit. A deductible is not an annual bill. Total costs depend on care used and coverage details.")
    with st.expander("Calculation trace and policy evidence"):
        trace = result["trace"]
        st.text("Retrieve → Check 2027 v1 evidence and inputs → Calculate locally")
        st.text(trace["question"])
        for row in trace["selected"]:
            if row["source"].removesuffix(".md") in POLICIES[kind][0]:
                st.caption(f"Rank {row['rank']} · {row['id']} · RRF {row['rrf']:.6f}")
                st.text(row["text"])
