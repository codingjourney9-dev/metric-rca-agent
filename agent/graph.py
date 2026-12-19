import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from tools.stats_tools import ALL_TOOLS

load_dotenv()

PROMPT = (
    "You are an RCA agent investigating conversion drops in DuckDB. "
    "Columns: period ('baseline'/'current'), geo, device, payment_method, channel, app_version, user_tier, converted (0/1). "
    "Steps: 1) Run run_proportion_ztest overall. "
    "2) If overall p >= 0.05, still run compute_contribution_score on geo and device to check for a localized small-segment bug; if the top slice has p < 0.01 in run_proportion_ztest, proceed to Step 4 to find the exact 2-dimension root cause, otherwise stop and return Verdict: FALSE_ALARM. "
    "3) If overall p < 0.05, run check_simpsons_paradox on device, channel, user_tier. If Mix is > 50% of the total drop (even if the tool prints 'No Simpson's Paradox') or paradox is detected, stop immediately and return Verdict: SIMPSONS_PARADOX with the shifted dimension. "
    "4) Otherwise run compute_contribution_score on ALL 6 single dimensions, pick the top 2 dimensions with the highest contribution, run compute_contribution_score on those 2 together, and verify the culprit slice with run_proportion_ztest. "
    "Only cite numbers from tool outputs. End with a single line 'Verdict: BUG' or 'Verdict: SIMPSONS_PARADOX' or 'Verdict: FALSE_ALARM', followed by Root Cause and Evidence."
)


class State(TypedDict):
    messages: Annotated[list, add_messages]
    steps: int


keys = [
    k.strip()
    for k in os.getenv("GOOGLE_API_KEYS", os.getenv("GOOGLE_API_KEY", "")).split(",")
    if k.strip()
]
if not keys:
    raise ValueError("No API keys found in GOOGLE_API_KEYS or GOOGLE_API_KEY")

key_idx = 0


def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        timeout=30,
        max_retries=1,
        google_api_key=keys[key_idx],
        vertexai=False,
    ).bind_tools(ALL_TOOLS)


llm = get_llm()


def call_model(state: State):
    global key_idx, llm
    for _ in range(len(keys)):
        try:
            res = llm.invoke(state["messages"])
            return {"messages": [res], "steps": state["steps"] + 1}
        except Exception as e:
            msg = str(e)
            if "429" in msg or "503" in msg or "RESOURCE_EXHAUSTED" in msg or "UNAVAILABLE" in msg:
                key_idx = (key_idx + 1) % len(keys)
                llm = get_llm()
                print(f"  switching to key #{key_idx + 1}...")
            else:
                raise
    raise RuntimeError("429 All API keys rate limited")


def route(state: State):
    if state["steps"] >= 18:
        return END
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and len(last.tool_calls) > 0:
        return "tools"
    return END


g = StateGraph(State)
g.add_node("agent", call_model)
g.add_node("tools", ToolNode(ALL_TOOLS))
g.set_entry_point("agent")
g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
g.add_edge("tools", "agent")
app = g.compile()


def extract_text(content):
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict))


def investigate(table_name: str):
    res = app.invoke({
        "messages": [
            SystemMessage(content=PROMPT),
            HumanMessage(content=f"Investigate conversion rate in `{table_name}`."),
        ],
        "steps": 0,
    })
    return extract_text(res["messages"][-1].content), res["messages"]


if __name__ == "__main__":
    for tbl in ["scenario_1", "scenario_15", "scenario_18"]:
        print(f"\n--- {tbl} ---")
        ans, _ = investigate(tbl)
        print(ans)