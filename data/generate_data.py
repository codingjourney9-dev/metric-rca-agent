import json
import os
import duckdb
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

geos = ["IN", "US", "UK", "DE"]
devices = ["iOS", "Android", "Web"]
payments = ["UPI", "Card", "Wallet", "NetBanking"]
channels = ["Organic", "Paid_Ads", "Referral", "Email"]
versions = ["v4.0", "v4.1", "v4.2"]
tiers = ["New", "Returning"]

scenarios = [
    {"id": 1, "type": "bug", "filters": {"device": "iOS", "app_version": "v4.2"}, "drop": 0.45, "desc": "iOS v4.2 crash"},
    {"id": 2, "type": "bug", "filters": {"payment_method": "UPI", "geo": "IN"}, "drop": 0.40, "desc": "India UPI failure"},
    {"id": 3, "type": "bug", "filters": {"device": "Android", "payment_method": "Card"}, "drop": 0.35, "desc": "Android Card timeout"},
    {"id": 4, "type": "bug", "filters": {"geo": "DE", "payment_method": "NetBanking"}, "drop": 0.50, "desc": "DE NetBanking outage"},
    {"id": 5, "type": "bug", "filters": {"channel": "Email", "user_tier": "New"}, "drop": 0.38, "desc": "New user email link broken"},
    {"id": 6, "type": "bug", "filters": {"device": "Web", "geo": "US"}, "drop": 0.30, "desc": "US Web checkout error"},
    {"id": 7, "type": "bug", "filters": {"app_version": "v4.0", "payment_method": "Wallet"}, "drop": 0.42, "desc": "v4.0 Wallet token bug"},
    {"id": 8, "type": "bug", "filters": {"geo": "UK", "device": "iOS"}, "drop": 0.35, "desc": "UK iOS payment bug"},
    {"id": 9, "type": "bug", "filters": {"channel": "Referral", "device": "Android"}, "drop": 0.40, "desc": "Android referral link bug"},
    {"id": 10, "type": "bug", "filters": {"user_tier": "Returning", "app_version": "v4.2"}, "drop": 0.32, "desc": "v4.2 saved card bug"},
    {"id": 11, "type": "bug", "filters": {"payment_method": "UPI"}, "drop": 0.30, "desc": "Global UPI degradation"},
    {"id": 12, "type": "bug", "filters": {"app_version": "v4.2"}, "drop": 0.25, "desc": "Bad v4.2 release"},
    {"id": 13, "type": "bug", "filters": {"geo": "US"}, "drop": 0.22, "desc": "US gateway latency"},
    {"id": 14, "type": "bug", "filters": {"device": "Web"}, "drop": 0.28, "desc": "Web frontend regression"},
    {"id": 15, "type": "simpsons_paradox", "shift_col": "device", "shift_val": "Web", "desc": "Traffic shifted to Web"},
    {"id": 16, "type": "simpsons_paradox", "shift_col": "channel", "shift_val": "Paid_Ads", "desc": "Paid_Ads traffic surge"},
    {"id": 17, "type": "simpsons_paradox", "shift_col": "user_tier", "shift_val": "New", "desc": "New user traffic surge"},
    {"id": 18, "type": "false_alarm", "desc": "Random noise"},
    {"id": 19, "type": "false_alarm", "desc": "Random noise"},
    {"id": 20, "type": "false_alarm", "desc": "Random noise"},
]


def get_probs(df):
    p = np.full(len(df), 0.78)
    p += np.where(df["device"] == "Web", -0.18, 0.0)
    p += np.where(df["device"] == "iOS", 0.05, 0.0)
    p += np.where(df["channel"] == "Paid_Ads", -0.12, 0.0)
    p += np.where(df["user_tier"] == "Returning", 0.06, -0.04)
    return np.clip(p, 0.05, 0.95)


def make_rows(n, period, shift_col=None, shift_val=None):
    def pick(opts, col):
        if shift_col == col and shift_val in opts:
            rem = 0.20 / (len(opts) - 1)
            w = [0.80 if x == shift_val else rem for x in opts]
            return rng.choice(opts, size=n, p=w)
        return rng.choice(opts, size=n)

    return pd.DataFrame({
        "period": period,
        "geo": pick(geos, "geo"),
        "device": pick(devices, "device"),
        "payment_method": pick(payments, "payment_method"),
        "channel": pick(channels, "channel"),
        "app_version": pick(versions, "app_version"),
        "user_tier": pick(tiers, "user_tier"),
    })


os.makedirs("data", exist_ok=True)
db_file = "data/payments.duckdb"
if os.path.exists(db_file):
    os.remove(db_file)

con = duckdb.connect(db_file)

for sc in scenarios:
    base = make_rows(5000, "baseline")
    if sc["type"] == "simpsons_paradox":
        curr = make_rows(5000, "current", sc["shift_col"], sc["shift_val"])
    else:
        curr = make_rows(5000, "current")

    p_base = get_probs(base)
    p_curr = get_probs(curr)

    if sc["type"] == "bug":
        mask = np.ones(len(curr), dtype=bool)
        for k, v in sc["filters"].items():
            mask &= (curr[k] == v)
        p_curr = np.where(mask, np.clip(p_curr - sc["drop"], 0.02, 0.95), p_curr)

    base["converted"] = rng.binomial(1, p_base)
    curr["converted"] = rng.binomial(1, p_curr)

    df = pd.concat([base, curr], ignore_index=True)
    con.execute(f"CREATE TABLE scenario_{sc['id']} AS SELECT * FROM df")

    b = base["converted"].mean() * 100
    c = curr["converted"].mean() * 100
    print(f"Scenario {sc['id']:2d} | {sc['type']:16s} | {b:.2f}% -> {c:.2f}% | {sc['desc']}")

con.close()

with open("data/scenarios.json", "w") as f:
    json.dump(scenarios, f, indent=2)

print("Done.")