import json
import os
import subprocess
import sys
import time
import pandas as pd
import streamlit as st
from agent.graph import investigate

st.set_page_config(page_title="Metric RCA Agent", layout="wide")

@st.cache_resource
def init_db():
    subprocess.run([sys.executable, "-m", "data.generate_data"], check=True)

init_db()

st.title("Autonomous Metric RCA Agent")
st.caption("LangGraph + DuckDB statistical root-cause analysis for conversion rate anomalies")

with open("data/scenarios.json") as f:
    scenarios = json.load(f)

tab_run, tab_bench = st.tabs(["Live Investigation", "Benchmark Results"])

with tab_run:
    options = {f"Scenario {s['id']} — {s['desc']}": s for s in scenarios}
    choice = st.selectbox("Select a scenario to investigate", list(options.keys()))
    sc = options[choice]
    tbl = f"scenario_{sc['id']}"

    if st.button("Run Investigation", type="primary"):
        t0 = time.time()
        with st.spinner(f"Investigating `{tbl}`..."):
            try:
                report, msgs = investigate(tbl)
                dt = round(time.time() - t0, 1)
                tool_calls = sum(
                    len(m.tool_calls) for m in msgs if hasattr(m, "tool_calls") and m.tool_calls
                )
            except Exception as e:
                st.error(f"Investigation failed: {e}")
                st.stop()

        c1, c2, c3 = st.columns(3)
        c1.metric("Table", tbl)
        c2.metric("Tool Calls", tool_calls)
        c3.metric("Latency", f"{dt}s")

        st.subheader("RCA Report")
        st.markdown(report)

        with st.expander("Agent Execution Trace", expanded=False):
            step = 0
            for m in msgs:
                if hasattr(m, "tool_calls") and m.tool_calls:
                    for tc in m.tool_calls:
                        step += 1
                        st.markdown(f"**Step {step} — Call `{tc['name']}`**")
                        st.json(tc["args"])
                elif m.type == "tool":
                    st.code(str(m.content), language="text")

with tab_bench:
    if os.path.exists("eval/results.json"):
        with open("eval/results.json") as f:
            results = json.load(f)
        df = pd.DataFrame(results)

        v_acc = df["verdict_pass"].mean() * 100
        r_acc = df["root_cause_pass"].mean() * 100
        avg_lat = df["latency_s"].mean()
        avg_tools = df["tool_calls"].mean()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Verdict Accuracy", f"{v_acc:.1f}%")
        m2.metric("Root-Cause Accuracy", f"{r_acc:.1f}%")
        m3.metric("Avg Latency", f"{avg_lat:.1f}s")
        m4.metric("Avg Tool Calls", f"{avg_tools:.1f}")

        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Run `python -m eval.run_benchmark` first to populate benchmark results.")