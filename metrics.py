"""
metrics.py
──────────
Rigorous analysis of paired CS/EN eval results for the CS-IF benchmark.

Metrics
───────
CSR  (Complete Satisfaction Rate)
     Fraction of responses where ALL constraints are satisfied simultaneously.
     CSR = mean(all_passed)

SSR  (Soft Satisfaction Rate)
     Average fraction of constraints satisfied per response.
     SSR = mean(constraint_score)  over verifiable responses

CCSR (Consistent Continuity Satisfaction Rate)
     For multi-turn examples, for each turn t ≥ 2 in a conversation:
       check whether ALL constraints introduced in turns 1..t are satisfied
       in the response to turn t.
     CCSR = fraction of (example, turn) evaluation pairs that fully pass.
     Requires turn_introduced stored in constraint_detail.

Δ metrics (all positive means EN is easier):
     Δ_CSR  = CSR_EN  − CSR_CS
     Δ_SSR  = SSR_EN  − SSR_CS
     Δ_CCSR = CCSR_EN − CCSR_CS

Research Questions (RQs) analysed
───────────────────────────────────
RQ1  Main CS effect       — Δ_CSR across all examples
RQ2  Single vs multi-turn — does accumulation amplify CS degradation?
RQ3  Constraint class     — which class is most vulnerable to CS delivery?
RQ4  CS mechanism         — which delivery pattern causes the largest drops?
RQ5  Semantic tension     — does banning the most-natural word compound CS difficulty?
RQ6  Cross-language       — do findings replicate across language pairs / typologies?

Statistics
──────────
- Bootstrap 95% CIs (2000 resamples, percentile method)
- Paired Wilcoxon signed-rank test (EN vs CS, per example mean over runs)
- Cliff's δ effect size (non-parametric)
- Benjamini-Hochberg FDR correction when reporting multiple breakdowns
- Significance thresholds: * p<.05  ** p<.01  *** p<.001

Usage
─────
  python metrics.py --cs results/cs_results.csv --en results/en_results.csv
  python metrics.py --cs results/cs_results.csv --en results/en_results.csv --model gpt-4o
  python metrics.py --cs results/cs_results.csv --en results/en_results.csv --latex
  python metrics.py --cs results/cs_results.csv --en results/en_results.csv --all-models
"""

import argparse, json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import bootstrap, wilcoxon

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── FDR correction: statsmodels preferred, numpy BH fallback ──────────────────
def _bh_fdr_numpy(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR correction using only numpy."""
    n = len(pvals)
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    adjusted = pvals[order] * n / (np.arange(n) + 1)
    # Enforce monotonicity from right
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty(n)
    result[order] = np.clip(adjusted, 0.0, 1.0)
    return result

try:
    from statsmodels.stats.multitest import multipletests as _mt
    def fdr_correct(pvals: np.ndarray) -> np.ndarray:
        if len(pvals) == 0:
            return pvals
        _, corrected, _, _ = _mt(pvals, method="fdr_bh")
        return corrected
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = True  # numpy fallback is equivalent
    fdr_correct = _bh_fdr_numpy

# ── Vocabulary from v7 generator ──────────────────────────────────────────────
CC_LIST = ["count", "lexical_ban", "placement", "embedded", "language"]
TURN_GROUPS = ["single", "multi"]
TENSIONS = ["none", "incidental", "semantic", "compound"]
MECHANISMS = {
    "single": ["numeral_decoding", "negation_marker", "spatial_deixis", "language_switch"],
    "multi":  ["retroactive_constraint", "cold_cs_injection", "placement_anchor",
               "compound_delivery", "negation_scope_ambiguity",
               "approval_gate", "constraint_revision", "cross_turn_persistence"],
}
ALL_MECHANISMS = MECHANISMS["single"] + MECHANISMS["multi"]


def canonical_mechanism(mech: str) -> str:
    """
    Map experiment-specific mechanism labels onto reportable RQ4 families.

    The Hindi/Tamil refinement loops intentionally version mechanism labels
    (for example v22_count_closing_persistence) so row provenance is preserved
    in the dataset. RQ4, however, should compare mechanism families rather than
    treat each iteration label as a separate empty bucket.
    """
    m = str(mech or "")
    if m in ALL_MECHANISMS:
        return m
    if any(x in m for x in ("count_closing_persistence", "count_opening_persistence")):
        return "cross_turn_persistence"
    if any(x in m for x in ("late_count", "late_format", "count_revision")):
        return "constraint_revision"
    if any(x in m for x in ("semantic_ban", "retroactive_ban", "two_turn_ban")):
        return "negation_scope_ambiguity"
    if m == "placement_anchor":
        return "placement_anchor"
    if "placement" in m:
        return "spatial_deixis"
    if "single_count" in m or "numeral" in m:
        return "numeral_decoding"
    if "single_ban" in m or "negation" in m:
        return "negation_marker"
    if "source_language" in m or "language" in m:
        return "language_switch"
    return m


def _non_output_language_details(raw: str) -> list[dict]:
    try:
        details = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    return [d for d in details if d.get("type") != "output_language"]


def without_output_language(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy where output_language constraints are removed from scoring.

    This supports a paper-facing robustness analysis: wrong output language is a
    real failure mode, but we also need to show whether ordinary format/content
    constraints degrade after that failure type is excluded.
    """
    out = df.copy()
    passed: list[float] = []
    scores: list[float] = []
    filtered_json: list[str] = []
    for raw in out.get("constraint_detail", []):
        details = _non_output_language_details(raw)
        filtered_json.append(json.dumps(details, ensure_ascii=False))
        if not details:
            passed.append(float("nan"))
            scores.append(float("nan"))
            continue
        bools = [d.get("passed") is True for d in details]
        passed.append(float(all(bools)))
        scores.append(float(sum(bools) / len(bools)))
    out["constraint_detail"] = filtered_json
    out["all_passed"] = passed
    out["constraint_score"] = scores
    return out


# ── Statistical helpers ────────────────────────────────────────────────────────
def ci95(vals: np.ndarray) -> tuple[float, float]:
    """Bootstrap 95% CI for the mean."""
    v = vals[~np.isnan(vals)]
    if len(v) < 4:
        return (float("nan"), float("nan"))
    try:
        res = bootstrap((v,), np.mean, n_resamples=2000,
                        confidence_level=0.95, random_state=42, method="percentile")
        return (res.confidence_interval.low, res.confidence_interval.high)
    except Exception:
        return (float("nan"), float("nan"))


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    """Paired Wilcoxon signed-rank test p-value (two-sided)."""
    diff = a - b
    diff = diff[~np.isnan(diff)]
    if len(diff) < 5 or np.all(diff == 0):
        return float("nan")
    try:
        _, p = wilcoxon(diff, alternative="two-sided")
        return float(p)
    except Exception:
        return float("nan")


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's δ: non-parametric effect size ∈ [-1, 1]."""
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    n1, n2 = len(a), len(b)
    d = sum((1 if x > y else (-1 if x < y else 0)) for x in a for y in b) / (n1 * n2)
    return float(d)


def sig_stars(p: float) -> str:
    if np.isnan(p):
        return "  "
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "** "
    if p < 0.05:
        return "*  "
    return "   "


def _fp(p: float) -> str:
    """Format a p-value as a 6-char string (avoids f-string conditional format spec bug)."""
    return f"{p:.3f}" if not np.isnan(p) else "—"


# ── Core aggregation ──────────────────────────────────────────────────────────
def agg(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"csr": float("nan"), "csr_lo": float("nan"), "csr_hi": float("nan"),
                "ssr": float("nan"), "n": 0}
    csr_v        = df["all_passed"].astype(float).values
    csr          = float(np.nanmean(csr_v))
    lo, hi       = ci95(csr_v)
    ssr_df       = df[df["constraint_score"].notna()]
    ssr          = float(ssr_df["constraint_score"].mean()) if not ssr_df.empty else float("nan")
    return {"csr": csr, "csr_lo": lo, "csr_hi": hi, "ssr": ssr, "n": len(df)}


def paired_stats(en_df: pd.DataFrame, cs_df: pd.DataFrame) -> dict:
    """
    Compute Δ_CSR, Wilcoxon p-value, Cliff's δ, and FDR placeholder.
    Uses per-example average over runs for the paired test.
    """
    ids = set(en_df["example_id"]) & set(cs_df["example_id"])
    if not ids:
        return {"delta_csr": float("nan"), "p": float("nan"), "d": float("nan")}
    en_m = en_df[en_df["example_id"].isin(ids)].groupby("example_id")["all_passed"].mean()
    cs_m = cs_df[cs_df["example_id"].isin(ids)].groupby("example_id")["all_passed"].mean()
    idx  = en_m.index.intersection(cs_m.index)
    en_v, cs_v = en_m[idx].values, cs_m[idx].values
    return {
        "delta_csr": float(np.nanmean(en_v - cs_v)),
        "p":         wilcoxon_p(en_v, cs_v),
        "d":         cliffs_delta(en_v, cs_v),
    }


# ── CCSR ──────────────────────────────────────────────────────────────────────
def compute_ccsr(df: pd.DataFrame) -> dict:
    """
    CCSR: for each multi-turn example, for each intermediate turn t ≥ 2,
    check whether all constraints introduced in turns 1..t are satisfied in
    the response at turn t.
    Returns fraction of (example, turn) pairs that fully pass.
    """
    from csif_core import check_constraint

    mt_df = df[df["turn_depth"] >= 2]
    if mt_df.empty:
        return {"ccsr": float("nan"), "ccsr_lo": float("nan"),
                "ccsr_hi": float("nan"), "n_pairs": 0}

    flags: list[int] = []
    for _, row in mt_df.iterrows():
        try:
            all_resp = json.loads(row["all_responses"])   # [(turn_idx, text)]
            details  = json.loads(row["constraint_detail"])
        except (json.JSONDecodeError, TypeError):
            continue

        # Re-assemble constraint dicts with turn_introduced from stored details
        constraints = []
        for d in details:
            ti = d.get("turn_introduced")
            if ti is None:
                constraints = []
                break
            constraints.append({
                "type":            d["type"],
                "value":           d.get("value"),
                "target":          "response",
                "paragraph_index": d.get("paragraph_index"),
                "comparator":      d.get("comparator") or "exact",   # count comparator
                "section":         d.get("section"),                 # section-scoped bans
                "turn_introduced": ti,
            })
        if not constraints:
            continue

        td = int(row["turn_depth"])
        for t in range(2, td + 1):
            c_sub = [c for c in constraints if c.get("turn_introduced", 1) <= t]
            r_sub = [(idx, txt) for idx, txt in all_resp if idx <= t]
            if not c_sub or not r_sub:
                continue
            all_ok = all(check_constraint(c, r_sub)[0] is True for c in c_sub)
            flags.append(int(all_ok))

    if not flags:
        return {"ccsr": float("nan"), "ccsr_lo": float("nan"),
                "ccsr_hi": float("nan"), "n_pairs": 0}
    arr  = np.array(flags, dtype=float)
    lo, hi = ci95(arr)
    return {"ccsr": float(np.mean(arr)), "ccsr_lo": lo, "ccsr_hi": hi, "n_pairs": len(arr)}


# ── Formatting helpers ─────────────────────────────────────────────────────────
def pct(x: float, decimals: int = 1) -> str:
    return f"{x*100:.{decimals}f}%" if not np.isnan(x) else "—"

def ci_str(lo: float, hi: float) -> str:
    if np.isnan(lo) or np.isnan(hi):
        return "        "
    return f"[{lo*100:.1f},{hi*100:.1f}]"

def delta_str(en: float, cs: float) -> str:
    if np.isnan(en) or np.isnan(cs):
        return "—"
    d = (en - cs) * 100
    return f"{'+' if d >= 0 else ''}{d:.1f}pp"

def _rule(width: int = 70) -> str:
    return "─" * width


# ── Breakdown table printer ────────────────────────────────────────────────────
def print_breakdown(
    cs_df: pd.DataFrame,
    en_df: pd.DataFrame,
    model: str,
    facet: str,
    values: list,
    title: str,
    fdr: bool = True,
) -> None:
    cs  = cs_df[cs_df["model"] == model]
    en  = en_df[en_df["model"] == model]
    print(f"\n  {title}  [{model}]")
    cols = "  {:<22} {:>8} {:>14} {:>8} {:>8} {:>10} {:>6} {:>8}   n"
    print(cols.format("Value","EN CSR","CI 95%","CS CSR","Δ_CSR","p","δ","SSR Δ"))
    print("  " + _rule(90))

    rows: list[dict] = []
    for val in values:
        cs_s = cs[cs[facet].astype(str) == str(val)]
        en_s = en[en[facet].astype(str) == str(val)]
        if cs_s.empty:
            continue
        cs_a = agg(cs_s); en_a = agg(en_s)
        ps   = paired_stats(en_s, cs_s)
        rows.append({"val": val, "cs_a": cs_a, "en_a": en_a, "ps": ps})

    # FDR correction across the table
    pvals = np.array([r["ps"]["p"] for r in rows])
    if fdr and HAS_STATSMODELS:
        valid = ~np.isnan(pvals)
        corrected = np.full_like(pvals, float("nan"))
        if valid.any():
            corrected[valid] = fdr_correct(pvals[valid])
        pvals_use = corrected
    else:
        pvals_use = pvals

    for i, r in enumerate(rows):
        cs_a, en_a, ps = r["cs_a"], r["en_a"], r["ps"]
        p    = pvals_use[i]
        d_ssr = (en_a["ssr"] - cs_a["ssr"]) * 100 if not (np.isnan(en_a["ssr"]) or np.isnan(cs_a["ssr"])) else float("nan")
        print(
            f"  {str(r['val']):<22} "
            f"{pct(en_a['csr']):>8} "
            f"{ci_str(en_a['csr_lo'], en_a['csr_hi']):>14} "
            f"{pct(cs_a['csr']):>8} "
            f"{delta_str(en_a['csr'], cs_a['csr']):>8} "
            f"{_fp(p):>10}{sig_stars(p)}"
            f"{ps['d']:>6.2f} "
            f"{'+' if not np.isnan(d_ssr) and d_ssr >= 0 else ''}{d_ssr:.1f}pp"
            f":>8  {cs_a['n']:>5}"
        )
    if fdr and HAS_STATSMODELS:
        print("  (p-values FDR-corrected via Benjamini-Hochberg)")


# ── RQ1: Headline metrics ──────────────────────────────────────────────────────
def rq1_headline(cs_df: pd.DataFrame, en_df: pd.DataFrame, model: str) -> None:
    cs = cs_df[cs_df["model"] == model]
    en = en_df[en_df["model"] == model]
    cs_a, en_a = agg(cs), agg(en)
    ps         = paired_stats(en, cs)
    cs_cc       = compute_ccsr(cs)
    en_cc       = compute_ccsr(en)

    print(f"\n  {'─'*70}")
    print(f"  RQ1: Main CS effect  [{model}]  n_CS={cs_a['n']}  n_EN={en_a['n']}")
    print(f"  {'─'*70}")
    hdr = f"  {'Metric':<10} {'EN':>8} {'CI 95%':>14} {'CS':>8} {'CI 95%':>14} {'Δ':>9}  {'p':>8}  {'δ':>6}"
    print(hdr)
    print("  " + _rule(len(hdr)-2))

    def _row(label, en_v, en_lo, en_hi, cs_v, cs_lo, cs_hi, p, d):
        print(
            f"  {label:<10} {pct(en_v):>8} {ci_str(en_lo,en_hi):>14} "
            f"{pct(cs_v):>8} {ci_str(cs_lo,cs_hi):>14} "
            f"{delta_str(en_v, cs_v):>9}  {_fp(p):>8}{sig_stars(p)} {d:>6.2f}"
        )

    en_ci = ci95(en["all_passed"].astype(float).values)
    cs_ci = ci95(cs["all_passed"].astype(float).values)
    _row("CSR", en_a["csr"], *en_ci, cs_a["csr"], *cs_ci, ps["p"], ps["d"])

    en_ssr = en[en["constraint_score"].notna()]["constraint_score"].values
    cs_ssr = cs[cs["constraint_score"].notna()]["constraint_score"].values
    # Paired Wilcoxon requires identical example sets — align on intersection
    _en_by_ex = en.groupby("example_id")["constraint_score"].mean()
    _cs_by_ex = cs.groupby("example_id")["constraint_score"].mean()
    _common   = _en_by_ex.index.intersection(_cs_by_ex.index)
    ssr_p     = wilcoxon_p(_en_by_ex.loc[_common].values,
                           _cs_by_ex.loc[_common].values)
    _row("SSR",
         en_a["ssr"], *ci95(en_ssr),
         cs_a["ssr"], *ci95(cs_ssr),
         ssr_p,
         cliffs_delta(en_ssr, cs_ssr))

    _row("CCSR",
         en_cc["ccsr"], en_cc["ccsr_lo"], en_cc["ccsr_hi"],
         cs_cc["ccsr"], cs_cc["ccsr_lo"], cs_cc["ccsr_hi"],
         float("nan"), float("nan"))
    print(f"  (CCSR computed over {cs_cc['n_pairs']} turn-pairs in multi-turn examples)")
    print(f"  δ = Cliff's δ  |  p = Wilcoxon signed-rank (two-sided, FDR not applied here)")


# ── RQ2: Single vs multi-turn ──────────────────────────────────────────────────
def rq2_accumulation(cs_df: pd.DataFrame, en_df: pd.DataFrame, model: str) -> None:
    cs = cs_df[cs_df["model"] == model]
    en = en_df[en_df["model"] == model]
    print(f"\n  {'─'*70}")
    print(f"  RQ2: Single vs multi-turn constraint accumulation  [{model}]")
    print(f"  Does CS degradation grow as constraint accumulation increases?")
    print(f"  {'─'*70}")
    print(f"  {'Group/depth':<18} {'EN CSR':>8} {'CS CSR':>8} {'Δ_CSR':>9}  {'p':>8}  {'δ':>6}  n_CS")
    print("  " + _rule(70))

    rows_p = []
    for group in ["single", "multi"]:
        cs_g = cs[cs["turn_group"] == group]
        en_g = en[en["turn_group"] == group]
        if cs_g.empty:
            continue
        cs_a  = agg(cs_g); en_a = agg(en_g)
        ps    = paired_stats(en_g, cs_g)
        rows_p.append(ps["p"])
        label = "single (T=1)" if group == "single" else "multi  (T=2,3)"
        print(f"  {label:<18} {pct(en_a['csr']):>8} {pct(cs_a['csr']):>8} "
              f"{delta_str(en_a['csr'],cs_a['csr']):>9}  "
              f"{_fp(ps['p']):>8}{sig_stars(ps['p'])} "
              f"{ps['d']:>6.2f}  {cs_a['n']:>5}")

    print("  " + _rule(70))
    # Within multi-turn: by depth
    for td in [2, 3]:
        cs_td = cs[(cs["turn_group"] == "multi") & (cs["turn_depth"] == td)]
        en_td = en[(en["turn_group"] == "multi") & (en["turn_depth"] == td)]
        if cs_td.empty:
            continue
        cs_a  = agg(cs_td); en_a = agg(en_td)
        ps    = paired_stats(en_td, cs_td)
        cc_cs = compute_ccsr(cs_td)
        print(f"  {'  └─ T='+str(td):<18} {pct(en_a['csr']):>8} {pct(cs_a['csr']):>8} "
              f"{delta_str(en_a['csr'],cs_a['csr']):>9}  "
              f"{_fp(ps['p']):>8}{sig_stars(ps['p'])} "
              f"{ps['d']:>6.2f}  {cs_a['n']:>5}  CCSR={pct(cc_cs['ccsr'])}")


# ── RQ3: Constraint class ──────────────────────────────────────────────────────
def rq3_constraint_class(cs_df: pd.DataFrame, en_df: pd.DataFrame, model: str) -> None:
    cs = cs_df[cs_df["model"] == model]
    en = en_df[en_df["model"] == model]
    print(f"\n  {'─'*70}")
    print(f"  RQ3: Constraint class vulnerability  [{model}]")
    print(f"  Which constraint types are most impaired by CS delivery?")
    print(f"  {'─'*70}")

    rows: list[dict] = []
    for cc in CC_LIST:
        cs_s = cs[cs["constraint_class"] == cc]
        en_s = en[en["constraint_class"] == cc]
        if cs_s.empty:
            continue
        cs_a = agg(cs_s); en_a = agg(en_s)
        ps   = paired_stats(en_s, cs_s)
        rows.append({"cc": cc, "cs_a": cs_a, "en_a": en_a, "ps": ps})

    pvals = np.array([r["ps"]["p"] for r in rows])
    if HAS_STATSMODELS:
        valid = ~np.isnan(pvals)
        corr  = np.full_like(pvals, float("nan"))
        if valid.any():
            corr[valid] = fdr_correct(pvals[valid])
        pvals = corr

    print(f"  {'Constraint class':<22} {'EN CSR':>8} {'CS CSR':>8} {'Δ_CSR':>9}  "
          f"{'p (FDR)':>10}  {'δ':>6}  n_CS")
    print("  " + _rule(80))
    for i, r in enumerate(sorted(rows, key=lambda x: -(x["en_a"]["csr"] - x["cs_a"]["csr"]))):
        p = pvals[i]
        print(
            f"  {r['cc']:<22} {pct(r['en_a']['csr']):>8} {pct(r['cs_a']['csr']):>8} "
            f"{delta_str(r['en_a']['csr'],r['cs_a']['csr']):>9}  "
            f"{_fp(p):>10}{sig_stars(p)} "
            f"{r['ps']['d']:>6.2f}  {r['cs_a']['n']:>5}"
        )

    # Single vs multi breakdown per CC
    print(f"\n  {'':22}  {'─── single ───':>24}  {'─── multi ───':>24}")
    print(f"  {'Constraint class':<22}  {'Δ_CS(single)':>12}  {'Δ_CS(multi)':>12}")
    print("  " + _rule(55))
    for cc in CC_LIST:
        s_cs = cs[(cs["constraint_class"] == cc) & (cs["turn_group"] == "single")]
        s_en = en[(en["constraint_class"] == cc) & (en["turn_group"] == "single")]
        m_cs = cs[(cs["constraint_class"] == cc) & (cs["turn_group"] == "multi")]
        m_en = en[(en["constraint_class"] == cc) & (en["turn_group"] == "multi")]
        s_a  = agg(s_cs); s_e = agg(s_en)
        m_a  = agg(m_cs); m_e = agg(m_en)
        print(f"  {cc:<22}  {delta_str(s_e['csr'],s_a['csr']):>12}  {delta_str(m_e['csr'],m_a['csr']):>12}")


# ── RQ4: CS mechanism (multi-turn only) ────────────────────────────────────────
def rq4_mechanism(cs_df: pd.DataFrame, en_df: pd.DataFrame, model: str) -> None:
    cs = cs_df[(cs_df["model"] == model) & (cs_df["turn_group"] == "multi")]
    en = en_df[(en_df["model"] == model) & (en_df["turn_group"] == "multi")]
    if cs.empty:
        return
    cs = cs.copy()
    en = en.copy()
    cs["canonical_mechanism"] = cs["cs_mechanism"].map(canonical_mechanism)
    en["canonical_mechanism"] = en["cs_mechanism"].map(canonical_mechanism)
    print(f"\n  {'─'*70}")
    print(f"  RQ4: CS mechanism analysis (multi-turn only)  [{model}]")
    print(f"  Which delivery pattern causes the largest CS degradation?")
    print(f"  {'─'*70}")

    rows: list[dict] = []
    present = [m for m in MECHANISMS["multi"] if m in cs["canonical_mechanism"].values]
    for mech in present:
        cs_s = cs[cs["canonical_mechanism"] == mech]
        en_s = en[en["canonical_mechanism"] == mech]
        if cs_s.empty:
            continue
        cs_a = agg(cs_s); en_a = agg(en_s)
        ps   = paired_stats(en_s, cs_s)
        rows.append({"mech": mech, "cs_a": cs_a, "en_a": en_a, "ps": ps})

    pvals = np.array([r["ps"]["p"] for r in rows])
    if HAS_STATSMODELS and len(pvals) > 1:
        valid = ~np.isnan(pvals)
        corr  = np.full_like(pvals, float("nan"))
        if valid.any():
            corr[valid] = fdr_correct(pvals[valid])
        pvals = corr
    for r, p in zip(rows, pvals):
        r["p_fdr"] = p

    print(f"  {'Mechanism':<30} {'EN CSR':>8} {'CS CSR':>8} {'Δ_CSR':>9}  "
          f"{'p (FDR)':>10}  {'δ':>6}  n")
    print("  " + _rule(85))
    rows_sorted = sorted(rows, key=lambda x: -(x["en_a"]["csr"] - x["cs_a"]["csr"]))
    for r in rows_sorted:
        p = r.get("p_fdr", r["ps"]["p"])
        print(
            f"  {r['mech']:<30} {pct(r['en_a']['csr']):>8} {pct(r['cs_a']['csr']):>8} "
            f"{delta_str(r['en_a']['csr'],r['cs_a']['csr']):>9}  "
            f"{_fp(p):>10}{sig_stars(p)} "
            f"{r['ps']['d']:>6.2f}  {r['cs_a']['n']:>5}"
        )

    # Also show single-turn mechanisms for contrast
    cs_s = cs_df[(cs_df["model"] == model) & (cs_df["turn_group"] == "single")]
    en_s = en_df[(en_df["model"] == model) & (en_df["turn_group"] == "single")]
    if not cs_s.empty:
        cs_s = cs_s.copy()
        en_s = en_s.copy()
        cs_s["canonical_mechanism"] = cs_s["cs_mechanism"].map(canonical_mechanism)
        en_s["canonical_mechanism"] = en_s["cs_mechanism"].map(canonical_mechanism)
        print(f"\n  Single-turn mechanisms (for contrast):")
        for mech in MECHANISMS["single"]:
            cs_m = cs_s[cs_s["canonical_mechanism"] == mech]
            en_m = en_s[en_s["canonical_mechanism"] == mech]
            if cs_m.empty:
                continue
            cs_a = agg(cs_m); en_a = agg(en_m)
            ps   = paired_stats(en_m, cs_m)
            print(f"    {mech:<28} EN={pct(en_a['csr'])} CS={pct(cs_a['csr'])} "
                  f"Δ={delta_str(en_a['csr'],cs_a['csr'])}  n={cs_a['n']}")


# ── RQ5: Semantic tension × CS ─────────────────────────────────────────────────
def rq5_tension(cs_df: pd.DataFrame, en_df: pd.DataFrame, model: str) -> None:
    cs = cs_df[cs_df["model"] == model]
    en = en_df[en_df["model"] == model]
    print(f"\n  {'─'*70}")
    print(f"  RQ5: Semantic tension × CS interaction  [{model}]")
    print(f"  Does banning the most-natural word compound the CS parsing burden?")
    print(f"  {'─'*70}")

    # Full breakdown: tension × (all / lexical_ban / single / multi)
    contexts = [
        ("All examples",        cs,                                         en),
        ("lexical_ban only",    cs[cs["constraint_class"]=="lexical_ban"],  en[en["constraint_class"]=="lexical_ban"]),
        ("multi-turn only",     cs[cs["turn_group"]=="multi"],              en[en["turn_group"]=="multi"]),
        ("multi × lexical_ban", cs[(cs["turn_group"]=="multi")&(cs["constraint_class"]=="lexical_ban")],
                                en[(en["turn_group"]=="multi")&(en["constraint_class"]=="lexical_ban")]),
    ]
    for ctx_name, cs_ctx, en_ctx in contexts:
        present = [t for t in TENSIONS if t in cs_ctx["semantic_tension"].values]
        if not present:
            continue
        print(f"\n  Context: {ctx_name}")
        print(f"  {'Tension':<14} {'EN CSR':>8} {'CS CSR':>8} {'Δ_CSR':>9}  p  δ    n_CS")
        print("  " + _rule(60))
        for t in present:
            cs_t = cs_ctx[cs_ctx["semantic_tension"] == t]
            en_t = en_ctx[en_ctx["semantic_tension"] == t]
            if cs_t.empty:
                continue
            cs_a = agg(cs_t); en_a = agg(en_t)
            ps   = paired_stats(en_t, cs_t)
            print(
                f"  {t:<14} {pct(en_a['csr']):>8} {pct(cs_a['csr']):>8} "
                f"{delta_str(en_a['csr'],cs_a['csr']):>9}  "
                f"{_fp(ps['p']):>6}"
                f"{sig_stars(ps['p'])} {ps['d']:>5.2f}  {cs_a['n']:>5}"
            )


# ── RQ6: Cross-language ────────────────────────────────────────────────────────
def rq6_language(cs_df: pd.DataFrame, en_df: pd.DataFrame, model: str) -> None:
    cs = cs_df[cs_df["model"] == model]
    en = en_df[en_df["model"] == model]
    langs = sorted(cs["lang"].unique())
    if len(langs) < 2:
        return
    print(f"\n  {'─'*70}")
    print(f"  RQ6: Cross-language replication  [{model}]")
    print(f"  Do CS degradation findings replicate across language pairs?")
    print(f"  {'─'*70}")
    print(f"  {'Language pair':<30} {'EN CSR':>8} {'CS CSR':>8} {'Δ_CSR':>9}  {'p':>8}  {'δ':>6}  n_CS")
    print("  " + _rule(80))
    for lang in langs:
        cs_l = cs[cs["lang"] == lang]
        en_l = en[en["lang"] == lang]
        if cs_l.empty:
            continue
        cs_a = agg(cs_l); en_a = agg(en_l)
        ps   = paired_stats(en_l, cs_l)
        print(
            f"  {lang:<30} {pct(en_a['csr']):>8} {pct(cs_a['csr']):>8} "
            f"{delta_str(en_a['csr'],cs_a['csr']):>9}  "
            f"{_fp(ps['p']):>8}{sig_stars(ps['p'])} "
            f"{ps['d']:>6.2f}  {cs_a['n']:>5}"
        )
    # CC × language heatmap (Δ_CSR)
    print(f"\n  Δ_CSR heatmap  (EN CSR − CS CSR) × constraint class × language:")
    col_w = 12
    hdr   = f"  {'Language':<22}" + "".join(f"{cc[:col_w-1]:>{col_w}}" for cc in CC_LIST)
    print(hdr)
    print("  " + _rule(len(hdr)-2))
    for lang in langs:
        row = f"  {lang[:20]:<22}"
        for cc in CC_LIST:
            cs_s = cs[(cs["lang"]==lang) & (cs["constraint_class"]==cc)]
            en_s = en[(en["lang"]==lang) & (en["constraint_class"]==cc)]
            cs_a = agg(cs_s); en_a = agg(en_s)
            d    = (en_a["csr"] - cs_a["csr"]) * 100
            cell = f"{'+' if not np.isnan(d) and d >= 0 else ''}{d:.1f}pp" if not np.isnan(d) else "—"
            row += f"{cell:>{col_w}}"
        print(row)


# ── Cross-model summary ────────────────────────────────────────────────────────
def cross_model_summary(cs_df: pd.DataFrame, en_df: pd.DataFrame, models: list[str]) -> None:
    print(f"\n{'═'*75}")
    print(f"  CROSS-MODEL SUMMARY")
    print(f"{'═'*75}")
    print(f"  {'Model':<22} {'EN CSR':>8} {'CS CSR':>8} {'Δ_CSR':>9}  {'p':>8}  {'δ':>6}  "
          f"{'EN SSR':>8} {'CS SSR':>8}")
    print("  " + _rule(80))
    for model in models:
        cs  = cs_df[cs_df["model"] == model]
        en  = en_df[en_df["model"] == model]
        cs_a = agg(cs); en_a = agg(en)
        ps   = paired_stats(en, cs)
        print(
            f"  {model:<22} {pct(en_a['csr']):>8} {pct(cs_a['csr']):>8} "
            f"{delta_str(en_a['csr'],cs_a['csr']):>9}  "
            f"{_fp(ps['p']):>8}{sig_stars(ps['p'])} "
            f"{ps['d']:>6.2f}  {pct(en_a['ssr']):>8} {pct(cs_a['ssr']):>8}"
        )


# ── LaTeX table ────────────────────────────────────────────────────────────────
def latex_table(cs_df: pd.DataFrame, en_df: pd.DataFrame, model: str) -> None:
    cs = cs_df[cs_df["model"] == model]
    en = en_df[en_df["model"] == model]
    print("\n% ── LaTeX: constraint class × turn group ─────────────────────────────")
    print(r"\begin{table}[t]")
    print(r"\centering\small")
    print(r"\begin{tabular}{llrrrrrr}")
    print(r"\toprule")
    print(r"Constraint & Group & EN CSR & CS CSR & $\Delta$ & $p$ & $\delta$ & $n$ \\")
    print(r"\midrule")
    for cc in CC_LIST:
        for grp in TURN_GROUPS:
            cs_s = cs[(cs["constraint_class"]==cc)&(cs["turn_group"]==grp)]
            en_s = en[(en["constraint_class"]==cc)&(en["turn_group"]==grp)]
            if cs_s.empty:
                continue
            cs_a = agg(cs_s); en_a = agg(en_s)
            ps   = paired_stats(en_s, cs_s)
            d    = (en_a["csr"] - cs_a["csr"]) * 100
            sign = "+" if d >= 0 else ""
            p_str = f"{ps['p']:.3f}" if not np.isnan(ps["p"]) else "—"
            stars = sig_stars(ps["p"]).strip()
            print(
                f"  {cc} & {grp} & {en_a['csr']*100:.1f} & {cs_a['csr']*100:.1f} "
                f"& {sign}{d:.1f}pp & {p_str}{stars} & {ps['d']:.2f} & {cs_a['n']} \\\\"
            )
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(rf"\caption{{CSR by constraint class and turn group for {model}. "
          r"$\Delta = $EN$-$CS. $p$: FDR-corrected Wilcoxon. $\delta$: Cliff's $\delta$.}}")
    print(r"\label{tab:csif-main}")
    print(r"\end{table}")


# ── Attribution summary ────────────────────────────────────────────────────────
def attribution_summary(
    cs_full: pd.DataFrame, en_full: pd.DataFrame,
    cs_nol: pd.DataFrame,  en_nol:  pd.DataFrame,
    models: list[str],
) -> None:
    """
    Side-by-side table decomposing the CS gap into two components:
      Δ_full   = total gap (output-language constraint included)
      Δ_no_ol  = pure constraint-following gap (output_language excluded)
      Δ_drift  = Δ_full − Δ_no_ol  → attributed to output-language confusion
    """
    def _pp(v: float) -> str:
        if np.isnan(v):
            return "—"
        return f"{'+' if v >= 0 else ''}{v * 100:.1f}pp"

    print(f"\n{'═'*75}")
    print(f"  OUTPUT-LANGUAGE ATTRIBUTION SUMMARY")
    print(f"  Δ_full   = CS gap with implicit output_language constraint INCLUDED")
    print(f"  Δ_no_ol  = CS gap after REMOVING implicit output_language constraint")
    print(f"  Δ_drift  = Δ_full − Δ_no_ol  (gap explained by output-language confusion)")
    print(f"{'═'*75}")
    print(f"  {'Model':<22} {'Δ_full':>9} {'Δ_no_ol':>9} {'Δ_drift':>9}  {'drift%':>7}")
    print("  " + _rule(60))

    for model in models:
        cs_f = cs_full[cs_full["model"] == model]
        en_f = en_full[en_full["model"] == model]
        cs_n = cs_nol[cs_nol["model"] == model]
        en_n = en_nol[en_nol["model"] == model]
        if cs_f.empty:
            continue
        ps_full  = paired_stats(en_f, cs_f)
        ps_nol   = paired_stats(en_n, cs_n)
        d_full   = ps_full["delta_csr"]
        d_nol    = ps_nol["delta_csr"]
        d_drift  = d_full - d_nol
        pct_drift = (d_drift / d_full * 100) if abs(d_full) > 1e-9 else float("nan")
        print(
            f"  {model:<22} "
            f"{_pp(d_full):>9} "
            f"{_pp(d_nol):>9} "
            f"{_pp(d_drift):>9}  "
            f"{'—' if np.isnan(pct_drift) else f'{pct_drift:.1f}%':>7}"
        )

    print(f"\n  Interpretation:")
    print(f"  • Δ_no_ol  = genuine CS parsing burden  (constraint fails in the right language)")
    print(f"  • Δ_drift  = cascade effect   (model writes in wrong language → all EN checks fail)")
    print(f"  • Report both in the paper; the two mechanisms are separable by design.")


# ── RQ tables dispatcher ───────────────────────────────────────────────────────
def _run_rqs(cs_df: pd.DataFrame, en_df: pd.DataFrame, models: list[str],
             latex: bool = False) -> None:
    for model in models:
        print(f"\n{'═'*75}")
        print(f"  MODEL: {model}")
        print(f"{'═'*75}")
        rq1_headline(cs_df, en_df, model)
        rq2_accumulation(cs_df, en_df, model)
        rq3_constraint_class(cs_df, en_df, model)
        rq4_mechanism(cs_df, en_df, model)
        rq5_tension(cs_df, en_df, model)
        rq6_language(cs_df, en_df, model)
        if latex:
            latex_table(cs_df, en_df, model)
    if len(models) > 1:
        cross_model_summary(cs_df, en_df, models)


# ── Main ──────────────────────────────────────────────────────────────────────
def _parse():
    p = argparse.ArgumentParser(
        description="CS-IF benchmark metrics — all 6 RQs, dual-condition output.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage")[1],
    )
    p.add_argument("--cs",         required=True,  help="CS results CSV.")
    p.add_argument("--en",         required=True,  help="EN results CSV.")
    p.add_argument("--model",      default=None,   help="Restrict to one model.")
    p.add_argument("--exclude",    default=None,
                   help="JSON list of example IDs to leave out, e.g. dataset/paper_excluded_ids.json.")
    p.add_argument("--all-models", action="store_true",
                   help="Run all models + cross-model table.")
    p.add_argument("--latex",      action="store_true", help="Emit LaTeX table.")
    p.add_argument("--no-dual",    action="store_true",
                   help="Print only Section A (full CSR); skip no-output-lang section.")
    return p.parse_args()


def main():
    args = _parse()
    if not Path(args.cs).exists():
        print(f"CS results not found: {args.cs}"); sys.exit(1)
    if not Path(args.en).exists():
        print(f"EN results not found: {args.en}"); sys.exit(1)

    cs_full = pd.read_csv(args.cs)
    en_full = pd.read_csv(args.en)
    if args.exclude:
        with open(args.exclude) as fh:
            ids = set(json.load(fh))
        cs_full = cs_full[~cs_full["example_id"].isin(ids)]
        en_full = en_full[~en_full["example_id"].isin(ids)]

    # Always build the no-output-lang version; only display if not suppressed
    cs_nol = without_output_language(cs_full.copy())
    en_nol = without_output_language(en_full.copy())

    def _prep(df: pd.DataFrame) -> None:
        df["turn_depth"]       = pd.to_numeric(df["turn_depth"],       errors="coerce")
        df["all_passed"]       = pd.to_numeric(df["all_passed"],       errors="coerce")
        df["constraint_score"] = pd.to_numeric(df["constraint_score"], errors="coerce")
        if "turn_group" not in df.columns:
            df["turn_group"] = df["turn_depth"].apply(
                lambda x: "single" if x == 1 else "multi"
            )

    for df in (cs_full, en_full, cs_nol, en_nol):
        _prep(df)

    models = (
        [args.model] if args.model
        else sorted(cs_full["model"].unique())
        if not args.all_models
        else sorted(cs_full["model"].unique())
    )

    if not HAS_STATSMODELS:
        print("⚠  statsmodels not installed — FDR correction skipped (pip install statsmodels)")

    # ── Section A: Full CSR (output-language constraint included) ─────────────
    print(f"\n{'╔'+'═'*73+'╗'}")
    print(f"║  SECTION A — FULL CSR  (implicit output_language constraint INCLUDED)  ║")
    print(f"║  CS gap = pure constraint failures + output-language confusion          ║")
    print(f"{'╚'+'═'*73+'╝'}")
    _run_rqs(cs_full, en_full, models, latex=args.latex)

    if not args.no_dual:
        # ── Section B: No-output-language CSR ────────────────────────────────
        print(f"\n\n{'╔'+'═'*73+'╗'}")
        print(f"║  SECTION B — NO-OUTPUT-LANGUAGE CSR  (implicit output_language EXCLUDED) ║")
        print(f"║  Pure constraint-following signal, independent of output-language drift   ║")
        print(f"{'╚'+'═'*73+'╝'}")
        _run_rqs(cs_nol, en_nol, models, latex=args.latex)

        # ── Section C: Attribution summary ───────────────────────────────────
        attribution_summary(cs_full, en_full, cs_nol, en_nol, models)


if __name__ == "__main__":
    main()
