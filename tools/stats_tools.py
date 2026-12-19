import duckdb
import numpy as np
from scipy.stats import norm
from langchain_core.tools import tool

DB_PATH = "data/payments.duckdb"
COLS = {"geo", "device", "payment_method", "channel", "app_version", "user_tier"}


def query_db(sql):
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        return con.execute(sql).fetchdf()
    finally:
        con.close()


@tool
def run_sql_slice(query: str) -> str:
    """Run a read-only SELECT query on payments.duckdb."""
    q = query.strip()
    up = q.upper()
    if not up.startswith("SELECT"):
        return "Error: Only SELECT queries allowed."
    for word in ["DROP ", "DELETE ", "UPDATE ", "INSERT ", "ALTER ", "CREATE "]:
        if word in up:
            return f"Error: {word.strip()} not allowed."
    try:
        df = query_db(q)
        if df.empty:
            return "0 rows returned."
        return df.head(50).to_string(index=False)
    except Exception as e:
        return f"SQL Error: {e}"


@tool
def run_proportion_ztest(table_name: str, where_clause: str = "") -> str:
    """Run a two-proportion Z-test comparing baseline vs current conversion."""
    cond = ""
    if where_clause.strip():
        cond = f"WHERE {where_clause}"

    sql = f"SELECT period, COUNT(*) AS n, SUM(converted) AS conv FROM {table_name} {cond} GROUP BY period"
    try:
        df = query_db(sql).set_index("period")
        if "baseline" not in df.index or "current" not in df.index:
            return "Error: missing baseline or current period."

        n1, c1 = int(df.loc["baseline", "n"]), int(df.loc["baseline", "conv"])
        n2, c2 = int(df.loc["current", "n"]), int(df.loc["current", "conv"])
        p1, p2 = c1 / n1, c2 / n2
        p_pool = (c1 + c2) / (n1 + n2)
        se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))

        if se == 0:
            return f"Base: {p1*100:.2f}% | Curr: {p2*100:.2f}% | p=1.0"

        z = (p2 - p1) / se
        pval = float(2 * (1 - norm.cdf(abs(z))))
        if pval < 0.05:
            status = "SIGNIFICANT (p < 0.05)"
        else:
            status = "NOT SIGNIFICANT"

        label = where_clause if where_clause.strip() else "OVERALL"
        return f"Slice: {label} | Base: {p1*100:.2f}% -> Curr: {p2*100:.2f}% | Diff: {(p2-p1)*100:+.2f} pp | z={z:.3f}, p={pval:.5f} | {status}"
    except Exception as e:
        return f"Error: {e}"


@tool
def compute_contribution_score(table_name: str, group_cols: str) -> str:
    """Rank segments by their contribution to the overall conversion drop."""
    cols = [c.strip() for c in group_cols.split(",") if c.strip()]
    if not cols or any(c not in COLS for c in cols):
        return f"Error: invalid columns. Use {sorted(COLS)}"

    col_str = ", ".join(cols)
    sql = f"SELECT {col_str}, period, COUNT(*) AS n, SUM(converted) AS conv FROM {table_name} GROUP BY {col_str}, period"
    try:
        df = query_db(sql)
        piv = df.pivot(index=cols, columns="period", values=["n", "conv"]).fillna(0)
        nb_tot = piv[("n", "baseline")].sum()
        nc_tot = piv[("n", "current")].sum()

        r_base = piv[("conv", "baseline")].sum() / nb_tot
        r_curr = piv[("conv", "current")].sum() / nc_tot
        tot_diff = r_curr - r_base

        res = []
        for idx, r in piv.iterrows():
            nb, nc = r[("n", "baseline")], r[("n", "current")]
            if nb == 0 or nc == 0:
                continue
            pb = r[("conv", "baseline")] / nb
            pc = r[("conv", "current")] / nc
            w = 0.5 * (nb / nb_tot + nc / nc_tot)
            impact = w * (pc - pb)
            share = 0.0
            if tot_diff != 0:
                share = (impact / tot_diff) * 100
            res.append((idx, pb * 100, pc * 100, (pc - pb) * 100, share))

        res.sort(key=lambda x: x[4], reverse=True)
        out = [f"Overall: {r_base*100:.2f}% -> {r_curr*100:.2f}% ({tot_diff*100:+.2f} pp)"]
        for seg, pb, pc, d, sh in res[:5]:
            out.append(f"  {seg}: {pb:.2f}% -> {pc:.2f}% ({d:+.2f} pp) | Contribution: {sh:.1f}%")
        return "\n".join(out)
    except Exception as e:
        return f"Error: {e}"


@tool
def check_simpsons_paradox(table_name: str, dimension: str) -> str:
    """Check if the overall drop is caused by traffic mix-shift (Simpson's Paradox)."""
    dim = dimension.strip()
    if dim not in COLS:
        return f"Error: dimension must be one of {sorted(COLS)}"

    sql = f"SELECT {dim} AS seg, period, COUNT(*) AS n, SUM(converted) AS conv FROM {table_name} GROUP BY {dim}, period"
    try:
        df = query_db(sql)
        piv = df.pivot(index="seg", columns="period", values=["n", "conv"]).fillna(0)
        nb_tot = piv[("n", "baseline")].sum()
        nc_tot = piv[("n", "current")].sum()

        rate_eff = 0.0
        mix_eff = 0.0
        for _, r in piv.iterrows():
            nb, nc = r[("n", "baseline")], r[("n", "current")]
            if nb == 0 or nc == 0:
                continue
            wb, wc = nb / nb_tot, nc / nc_tot
            pb, pc = r[("conv", "baseline")] / nb, r[("conv", "current")] / nc
            rate_eff += 0.5 * (wb + wc) * (pc - pb)
            mix_eff += 0.5 * (pb + pc) * (wc - wb)

        tot = rate_eff + mix_eff
        mix_share = 0.0
        if tot != 0:
            mix_share = (mix_eff / tot) * 100

        if abs(tot) > 0.015 and mix_share >= 70.0 and abs(rate_eff) < 0.015:
            verdict = "SIMPSONS PARADOX DETECTED (traffic mix-shift)"
        else:
            verdict = "No Simpson's Paradox"

        return f"Dim: {dim} | Total: {tot*100:+.2f} pp | Rate: {rate_eff*100:+.2f} pp | Mix: {mix_eff*100:+.2f} pp ({mix_share:.1f}%) | {verdict}"
    except Exception as e:
        return f"Error: {e}"


ALL_TOOLS = [run_sql_slice, run_proportion_ztest, compute_contribution_score, check_simpsons_paradox]


if __name__ == "__main__":
    print(run_proportion_ztest.invoke({"table_name": "scenario_1"}))
    print(compute_contribution_score.invoke({"table_name": "scenario_1", "group_cols": "device, app_version"}))
    print(check_simpsons_paradox.invoke({"table_name": "scenario_15", "dimension": "device"}))
    print(run_proportion_ztest.invoke({"table_name": "scenario_18"}))