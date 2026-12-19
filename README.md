# Metric RCA Agent

A root-cause analysis agent built with LangGraph, DuckDB, and Gemini to investigate conversion rate drops.

Instead of passing raw data to an LLM, the agent calls Python/DuckDB statistical tools (proportion Z-tests, mix-shift decomposition, and contribution scoring) to isolate the exact segment causing a drop.

## How it works

1. Runs a global proportion Z-test (`run_proportion_ztest`) between baseline and current periods. If p >= 0.05, it scans `geo` and `device` for localized small-segment bugs before calling it a `FALSE_ALARM`.
2. Checks for Simpson's Paradox (`check_simpsons_paradox`) across `device`, `channel`, and `user_tier`. If traffic mix-shift accounts for >50% of the drop, it returns `SIMPSONS_PARADOX`.
3. Scores all 6 single dimensions (`compute_contribution_score`), picks the top 2 contributors, checks their 2D combination, and verifies the final slice with a Z-test.

`agent/graph.py` also rotates through multiple Gemini API keys automatically if a key hits a 429/503 rate limit mid-run.

## Benchmark Results

Tested on 20 synthetic DuckDB scenarios (14 bugs, 3 Simpson's Paradox shifts, 3 false alarms):

- Verdict Accuracy: 19/20 (95.0%)
- Root-Cause Accuracy: 19/20 (95.0%)
- Breakdown: 14/14 bugs, 3/3 Simpson's Paradox, 2/3 false alarms

The 1 miss (Scenario 18, false alarm) is a multiple-testing false positive from scanning individual slices at p < 0.01 when the global drop wasn't significant.

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the root folder with your Gemini API key(s):

```env
GOOGLE_API_KEYS=key1,key2,key3
```

Generate the DuckDB tables and run the app or benchmark:

```bash
python -m data.generate_data
streamlit run app.py
python -m eval.run_benchmark
```