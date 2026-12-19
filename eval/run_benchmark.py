import json
import time
from agent.graph import investigate

with open("data/scenarios.json") as f:
    scenarios = json.load(f)


def check_verdict(report, expected_type):
    text = report.upper()
    if expected_type == "bug":
        return (
            "VERDICT: BUG" in text
            or "**VERDICT:** BUG" in text
            or "VERDICT\n**BUG**" in text
            or ("BUG" in text and "SIMPSONS_PARADOX" not in text and "FALSE_ALARM" not in text)
        )
    if expected_type == "simpsons_paradox":
        return "SIMPSONS_PARADOX" in text
    if expected_type == "false_alarm":
        return "FALSE_ALARM" in text
    return False


def check_root_cause(report, sc):
    text = report.lower()
    if sc["type"] == "bug":
        return all(v.lower() in text for v in sc["filters"].values())
    if sc["type"] == "simpsons_paradox":
        return sc["shift_col"].lower() in text or sc["shift_val"].lower() in text
    return True


def run_with_retry(tbl, retries=4):
    for attempt in range(retries):
        try:
            return investigate(tbl)
        except Exception as e:
            msg = str(e)
            if ("429" in msg or "503" in msg or "RESOURCE_EXHAUSTED" in msg) and attempt < retries - 1:
                wait = 25 * (attempt + 1)
                print(f"  rate limited on {tbl}, waiting {wait}s...")
                time.sleep(wait)
            else:
                raise


results = []
verdict_ok = 0
root_ok = 0

for sc in scenarios:
    tbl = f"scenario_{sc['id']}"
    t0 = time.time()
    try:
        report, msgs = run_with_retry(tbl)
        v_pass = check_verdict(report, sc["type"])
        r_pass = v_pass and check_root_cause(report, sc)
        tool_calls = sum(len(m.tool_calls) for m in msgs if hasattr(m, "tool_calls") and m.tool_calls)
    except Exception as e:
        print(f"  ERROR on {tbl}: {e}")
        report = f"ERROR: {e}"
        v_pass = False
        r_pass = False
        tool_calls = 0

    dt = round(time.time() - t0, 1)
    verdict_ok += int(v_pass)
    root_ok += int(r_pass)

    results.append({
        "id": sc["id"],
        "type": sc["type"],
        "desc": sc["desc"],
        "verdict_pass": v_pass,
        "root_cause_pass": r_pass,
        "tool_calls": tool_calls,
        "latency_s": dt,
    })
    print(f"Scenario {sc['id']:2d} | {sc['type']:16s} | Verdict: {'PASS' if v_pass else 'FAIL'} | Root: {'PASS' if r_pass else 'FAIL'} | Tools: {tool_calls:2d} | {dt}s")
    time.sleep(2)

print(f"\nVerdict Accuracy:    {verdict_ok}/{len(scenarios)} ({verdict_ok/len(scenarios)*100:.1f}%)")
print(f"Root-Cause Accuracy: {root_ok}/{len(scenarios)} ({root_ok/len(scenarios)*100:.1f}%)")

with open("eval/results.json", "w") as f:
    json.dump(results, f, indent=2)