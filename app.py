"""
Credit Risk Query Engine: Streamlit app.

Ask the commercial loan portfolio a question in plain English. Each question is
routed to a verified SQL template or to freshly generated SQL, validated, run on a
read-only database, and answered in a short narrative with the full trace shown.
"""

import json
import os

import pandas as pd
import streamlit as st

import query_engine as engine

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "credit_risk_portfolio.db")
TEST_CSV = os.path.join(APP_DIR, "test_queries.csv")

st.set_page_config(page_title="Credit Risk Query Engine", page_icon="🏦", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');
    html, body, [class*="css"] { font-family: 'Public Sans', sans-serif; }
    h1, h2, h3 { font-family: 'Source Serif 4', serif; letter-spacing: -0.01em; }
    .block-container { padding-top: 2rem; max-width: 1100px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Credentials: Streamlit secrets first, then environment variables, then config.json
# ---------------------------------------------------------------------------
def load_credentials():
    api_key, base_url = None, None
    try:
        api_key = st.secrets["OPENAI_API_KEY"]
        base_url = st.secrets.get("OPENAI_BASE_URL") or st.secrets.get("OPENAI_API_BASE")
    except Exception:
        pass
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    base_url = base_url or os.environ.get("OPENAI_BASE_URL")
    config_path = os.path.join(APP_DIR, "config.json")
    if (not api_key) and os.path.exists(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
        api_key = cfg.get("OPENAI_API_KEY")
        base_url = base_url or cfg.get("OPENAI_API_BASE")
    return api_key, base_url


@st.cache_resource(show_spinner=False)
def get_connection(api_key, base_url):
    """Create the models and the read-only database connection once per session."""
    engine.configure_models(api_key, base_url)
    return engine.open_database(DB_PATH)


@st.cache_data(show_spinner=False)
def load_test_cases():
    return pd.read_csv(TEST_CSV)


def ask(question, conn):
    """Run the pipeline and return the result, or an error message."""
    try:
        return engine.run_pipeline(question, conn), None
    except Exception as e:  # network, key or model errors
        return None, f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------
def show_result(res, expected_route=None, expected_id=None, key_prefix="free"):
    """Answer, key facts, trace and data for one pipeline result."""
    gate = res["gate_result"]

    if res["escalated"]:
        st.warning(res["narrative"])
    else:
        with st.container(border=True):
            # "$" must be escaped, otherwise Streamlit reads $...$ as a math formula
            st.markdown(res["narrative"].replace("$", "\\$"))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Route", res["route"].capitalize())
    c2.metric("Matched template", res["query_id"] or "None (generated)")
    c3.metric("Validation", "Passed" if gate["passed"] else "Escalated")
    c4.metric("Confidence", res["confidence"] if res["confidence"] is not None else "n/a")

    if expected_route is not None:
        got_id = res["query_id"]
        route_ok = res["route"] == expected_route
        id_ok = (got_id == expected_id) if expected_id else (got_id is None)
        st.caption(
            f"Expected route: {expected_route}"
            + (f" / {expected_id}" if expected_id else "")
            + f"  |  Route correct: {'yes' if route_ok else 'no'}"
            + f"  |  Template correct: {'yes' if id_ok else 'no'}"
        )

    with st.expander("How this answer was produced", expanded=True):
        st.markdown(f"**Route decision:** {res['route']}. {res['match_reason']}")
        if res["route"] == "verified":
            st.markdown(f"**Matched verified query:** {res['query_id']}")
        else:
            st.markdown("**Generated SQL:**")
            st.code(res["candidate_sql"], language="sql")
        st.markdown(
            f"**Validation gate:** passed = {gate['passed']}"
            + (f", failed check = {gate['failed_check']}" if gate["failed_check"] else "")
            + f", relevance confidence = {gate['relevance_confidence']}"
        )
        st.markdown(f"**Retry used:** {res['retry_used']}  |  **Escalated:** {res['escalated']}")
        if res["warnings"]:
            st.markdown(f"**Result warnings:** {res['warnings']}")
        if res["executed_sql"]:
            st.markdown("**Executed SQL:**")
            st.code(res["executed_sql"], language="sql")
            st.markdown(f"**Rows returned:** {res['row_count']}")

    df = res["dataframe"]
    if df is not None and not df.empty:
        st.markdown("**Result data**")
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Download result as CSV", df.to_csv(index=False),
                           file_name="query_result.csv", mime="text/csv",
                           key=f"dl_{key_prefix}_{abs(hash(res['user_question']))}")


def expected_of(row):
    exp_id = row["Expected Query ID"]
    return row["Expected Route"], (None if pd.isna(exp_id) else exp_id)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("Credit Risk Query Engine")
st.write("Ask the commercial loan portfolio a question in plain English. "
         "Answers come from a read-only database, and every answer shows how it was produced.")

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. **Route:** a verified template or new SQL\n"
        "2. **Validate:** five safety and relevance checks\n"
        "3. **Retry:** one fix attempt for generated SQL\n"
        "4. **Execute:** read-only database\n"
        "5. **Answer:** a short, focused narrative"
    )
    st.caption(f"Generator model: {engine.GENERATOR_MODEL}  \nReviewer model: {engine.EVALUATOR_MODEL}")
    st.caption("Amounts in columns ending _mn are in millions of USD. "
               "NPA means Substandard, Doubtful or Loss loans.")

api_key, base_url = load_credentials()
if not api_key:
    st.error("No OpenAI API key found. Add OPENAI_API_KEY to the app's Secrets "
             "(Streamlit Cloud: App settings, Secrets) or to a local config.json.")
    st.stop()

conn = get_connection(api_key, base_url)
tests = load_test_cases()

if "tc_results" not in st.session_state:
    st.session_state["tc_results"] = {}
if "free_result" not in st.session_state:
    st.session_state["free_result"] = None

tab_ask, tab_tests = st.tabs(["Ask a question", "Test cases"])

# ----- Tab 1: free-form question -----
with tab_ask:
    question = st.text_area(
        "Your question",
        placeholder="For example: What is the total portfolio outstanding by loan category?",
        height=90,
    )
    if st.button("Ask", type="primary"):
        if not question.strip():
            st.info("Type a question first.")
        else:
            with st.spinner("Routing, validating and running your question..."):
                res, err = ask(question.strip(), conn)
            st.session_state["free_result"] = (res, err)

    stored = st.session_state["free_result"]
    if stored:
        res, err = stored
        if err:
            st.error(err)
        else:
            show_result(res)

# ----- Tab 2: the five test cases -----
with tab_tests:
    labels = [f"{r['Test Case']}: {r['User Query']}" for _, r in tests.iterrows()]
    choice = st.selectbox("Choose a test case", labels,
                          on_change=lambda: st.session_state.update(tc_view="single"))
    idx = labels.index(choice)
    row = tests.iloc[idx]
    code = row["Test Case"]

    col_a, col_b = st.columns(2)
    run_one = col_a.button("Run this test case", type="primary")
    run_all = col_b.button("Run all five test cases")

    if run_one:
        st.session_state["tc_view"] = "single"
        with st.spinner(f"Running {code}..."):
            st.session_state["tc_results"][code] = ask(row["User Query"], conn)

    if run_all:
        st.session_state["tc_view"] = "all"
        progress = st.progress(0.0, text="Running all test cases...")
        for i, (_, r) in enumerate(tests.iterrows()):
            st.session_state["tc_results"][r["Test Case"]] = ask(r["User Query"], conn)
            progress.progress((i + 1) / len(tests), text=f"Finished {r['Test Case']}")
        progress.empty()

    done = st.session_state["tc_results"]

    if st.session_state.get("tc_view") == "all":
        # Summary of routing accuracy, mirroring the notebook's evaluation
        summary, path_hits, query_hits, verified_rows = [], 0, 0, 0
        for _, r in tests.iterrows():
            res, err = done.get(r["Test Case"], (None, "not run"))
            exp_route, exp_id = expected_of(r)
            if res is None:
                summary.append({"Test case": r["Test Case"], "Expected": exp_route,
                                "Got": "error", "Match": "no"})
                continue
            ok_route = res["route"] == exp_route
            path_hits += ok_route
            if exp_route == "verified":
                verified_rows += 1
                query_hits += (res["query_id"] == exp_id)
            summary.append({
                "Test case": r["Test Case"],
                "Expected": f"{exp_route} {exp_id or ''}".strip(),
                "Got": f"{res['route']} {res['query_id'] or ''}".strip(),
                "Match": "yes" if ok_route and (res["query_id"] == exp_id) else "no",
            })
        st.subheader("Summary")
        st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)
        st.caption(f"Route accuracy: {path_hits}/{len(tests)}. "
                   f"Verified template accuracy: {query_hits}/{verified_rows}.")

        for _, r in tests.iterrows():
            res, err = done.get(r["Test Case"], (None, "not run"))
            st.divider()
            st.subheader(f"{r['Test Case']}: {r['User Query']}")
            if err:
                st.error(err)
            else:
                exp_route, exp_id = expected_of(r)
                show_result(res, exp_route, exp_id, key_prefix=r["Test Case"])
    elif code in done:
        res, err = done[code]
        st.subheader(f"{code}: {row['User Query']}")
        if err:
            st.error(err)
        else:
            exp_route, exp_id = expected_of(row)
            show_result(res, exp_route, exp_id, key_prefix=code + "_single")
    else:
        st.info('Press "Run this test case" to see the answer and trace for the selected case.')
