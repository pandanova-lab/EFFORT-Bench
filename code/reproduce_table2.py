"""Reproduce Table 2 of the paper (cross-domain capabilities of the same LLMs, Legal and Software) from the released item-level files.

Usage:  python code/reproduce_table2.py [--data data] [--csv table2_cells.csv]
Needs numpy, pandas and scipy. Runs in about 10 minutes (the permutation nulls dominate).

Every cell is recomputed from item-level predictions and labels. Columns, for each domain:
  Forecast skill vs prior (%)   1 - mean pinball loss of the LLM at state C (its valid answers) / mean pinball loss of the hierarchical
                                prior. Legal: prior at state A on all 1,000 matters. Software: prior on the same issues. Not tested.
  Excess ranking skill (d rho)  Spearman correlation of p50 at state C with the outcome, minus its mean under permutation of p50
                                within strata. Legal strata: practice group x early-activity bin; the null mean is the Monte Carlo mean
                                of 1,000 permutations. Software strata: project; the null mean is the exact permutation mean, and the
                                1,000 permutations give the p-value only. One-sided p = (1 + #null >= observed) / 1001, Holm-adjusted
                                across the baselines of the domain (Legal: 20 baselines, 12 LLMs + 8 non-LLM; Software: 18 baselines
                                with the 10 general LLMs, 20 with the two legal-domain LLMs added, as in the paper).
  Own vs donor narrative (%)    (L_CS - L_C) / L_CS: relative reduction in mean pinball loss with the case's own narratives (C) instead
                                of a matched donor's (CS), on the items where both answers are valid. Two-sided paired cluster-bootstrap
                                p, Holm-adjusted within the model's family of four evidence contrasts (BS->B, CS->C, N->C, B->N).
95% CIs (appendix table): cluster bootstrap, 2,000 replicates, clusters = clients (Legal) or projects (Software). Percentile intervals,
except the basic interval (2 x estimate - quantiles) for excess ranking skill.
Footer: Spearman correlation, across the 10 general-purpose LLMs, of forecast skill and the own-vs-donor effect, in each domain, and its
difference; CIs from 2,000 joint replicates that resample models and items.
Ranking (best / second best) is among the 10 general-purpose LLMs; the two legal-domain LLMs are not ranked.
The random streams (seed 20261116) and loop orders are those of the paper's analysis, so p-values and CIs reproduce exactly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
SEED, N_BOOT, N_PERM, ALPHA = 20261116, 2000, 1000, 0.05
Q = (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))
GENERAL = ["GPT-5.5", "Gemini 3.1 Flash-Lite", "GPT-4o-mini", "Claude Haiku 5.5", "Qwen3-8B", "Qwen3-32B", "Gemma-3-27B", "GPT-oss-20B",
           "Llama-3.3-70B", "Mistral-7B"]
LEGAL_LLMS = ["GLM-5.3-FlashX-Legal", "SaulLM-7B"]
LLMS = GENERAL + LEGAL_LLMS
# non-LLM baselines in the ranking-skill Holm family, in the order of the paper's analysis, with their (dev-selected) state
LEGAL_NONLLM = [("Linear QR", "sup:linear_qr@B"), ("LightGBM", "sup:lgbm@B"), ("CatBoost", "sup:catboost@B"), ("Hurdle", "sup:hurdle@B"),
                ("TF-IDF text", "sup:text@C"), ("kNN (k=20)", "sup:knn@T[k=20]"), ("Hier. prior", "sup:prior_hier@A"), ("Progress", "sup:progress@T")]
SW_NONLLM = ["Linear QR", "LightGBM", "CatBoost", "Hurdle", "TF-IDF text", "kNN (k=20)", "Hier. prior", "Progress"]
CONTRASTS = [("BS", "B"), ("CS", "C"), ("N", "C"), ("B", "N")]  # (altered / base evidence, new evidence)
GROUPS = [("Commercial LLMs", GENERAL[:4]), ("Open-Weight LLMs", GENERAL[4:]), ("Legal-Domain LLMs (not ranked)", LEGAL_LLMS)]
SHORT = {"Gemini 3.1 Flash-Lite": "Gemini 3.1 FL", "Claude Haiku 5.5": "Claude Haiku", "GLM-5.3-FlashX-Legal": "GLM Legal"}


# ---------------------------------------------------------------- statistics
def item_loss(y, g) -> np.ndarray:
    """Pinball loss per item, averaged over tau = 0.1, 0.5, 0.9."""
    out = 0.0
    for q, t in Q:
        d = y - g[q].to_numpy(float)
        out = out + np.maximum(t * d, (t - 1) * d)
    return out / 3


def boot_weights(clusters) -> np.ndarray:
    """2,000 cluster-bootstrap replicates as item weights (count of draws of the item's cluster); a fresh stream per call."""
    cl = np.unique(np.asarray(clusters), return_inverse=True)[1]
    nc = cl.max() + 1
    rng = np.random.default_rng(SEED)
    return np.vstack([np.bincount(rng.integers(0, nc, nc), minlength=nc)[cl].astype(float) for _ in range(N_BOOT)])


def ci(r) -> tuple[float, float]:
    r = np.asarray(r)[np.isfinite(r)]
    return float(np.quantile(r, ALPHA / 2)), float(np.quantile(r, 1 - ALPHA / 2))


def boot_p(r) -> float:
    r = np.asarray(r)[np.isfinite(r)]
    return min(1.0, 2 * min((np.sum(r <= 0) + 1) / (len(r) + 1), (np.sum(r >= 0) + 1) / (len(r) + 1)))


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    out, run = np.full(len(p), np.nan), 0.0
    for i, j in enumerate(np.argsort(p, kind="mergesort")):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        out[j] = run
    return out


def wstats(xinv, yinv, sidx, w) -> tuple[float, float]:
    """Weighted Spearman (count-weighted midranks) and the exact mean of the within-stratum permutation null."""
    def wrank(inv):
        T = np.bincount(inv, w)
        return (np.cumsum(T) - T + (T + 1) / 2)[inv]
    rx, ry = wrank(xinv), wrank(yinv)
    W = w.sum()
    mx, my = (w * rx).sum() / W, (w * ry).sum() / W
    dx, dy = rx - mx, ry - my
    den = np.sqrt((w * dx * dx).sum() / W * ((w * dy * dy).sum() / W))
    sw = np.bincount(sidx, w)
    sm = np.divide(np.bincount(sidx, w * rx), sw, out=np.zeros_like(sw), where=sw > 0)
    return (w * dx * dy).sum() / W / den, (w * (sm[sidx] - mx) * dy).sum() / W / den


def excess_boot(x, y, strata, clusters):
    """Bootstrap replicates of (weighted Spearman - exact null mean)."""
    xinv, yinv, sidx = np.unique(x, return_inverse=True)[1], np.unique(y, return_inverse=True)[1], pd.factorize(strata)[0]
    R = np.array([wstats(xinv, yinv, sidx, w) for w in boot_weights(clusters)])
    return R[:, 0] - R[:, 1], wstats(xinv, yinv, sidx, np.ones(len(x)))


def perm_null(x, y, strata, rng, corr) -> np.ndarray:
    groups = [np.flatnonzero(strata == s) for s in pd.unique(strata)]
    null = np.empty(N_PERM)
    for k in range(N_PERM):
        xp = x.copy()
        for g in groups:
            xp[g] = x[rng.permutation(g)]
        null[k] = corr(xp, y)
    return null


def spearman_legal(x, y) -> float:
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def spearman_software(x, y) -> float:
    return pd.Series(x).rank().corr(pd.Series(y).rank())


def grounding(get, y, clusters, model) -> tuple[dict, dict]:
    """The four evidence contrasts of one model; returns the CS->C cell (Holm within the four) and its bootstrap replicates."""
    fam = []
    for base, new in CONTRASTS:
        b, n = get(model, base), get(model, new)
        ok = b.valid.to_numpy() & n.valid.to_numpy()
        lb, ln = item_loss(y[ok], b[ok]), item_loss(y[ok], n[ok])
        W = boot_weights(clusters[ok])
        reps = ((W @ lb) - (W @ ln)) / (W @ lb)
        fam.append({"contrast": f"{base}->{new}", "estimate": (lb.mean() - ln.mean()) / lb.mean(), "ci": ci(reps), "p": boot_p(reps),
                    "n": int(ok.sum()), "reps": reps})
    for f, h in zip(fam, holm([f["p"] for f in fam])):
        f["p_holm"] = h
    cs = fam[1]
    return {"estimate": cs["estimate"], "ci": cs["ci"], "p_holm": cs["p_holm"], "n": cs["n"]}, cs["reps"]


# ---------------------------------------------------------------- Legal
def legal(data: Path):
    d = data / "legal"
    items = pd.read_csv(d / "test_items.csv", dtype={"item_id": str}).set_index("item_id").sort_index()
    ids = items.index
    y = pd.read_csv(d / "test_labels.csv", dtype={"item_id": str}).set_index("item_id").y.loc[ids].to_numpy(float)
    cl = items.client_cluster.to_numpy()
    strata = (items.practice_group.astype(str) + "|" + items.early_bin.astype(str)).to_numpy()
    llm = pd.read_csv(d / "predictions_llm.csv", dtype={"item_id": str})
    nl = pd.read_csv(d / "predictions_nonllm.csv", dtype={"item_id": str})
    P = {k: g.set_index("item_id").reindex(ids) for k, g in llm.groupby(["model", "condition"])}
    for cid, g in nl.groupby("config_id"):
        P[(cid, g.condition.iloc[0])] = g.set_index("item_id").reindex(ids)

    def get(m, c):
        g = P[(m, c)]
        return g.assign(valid=g.valid.fillna(False).astype(bool))

    prior = get("sup:prior_hier@A", "A")
    assert prior.valid.all()
    lp = item_loss(y, prior)
    W = boot_weights(cl)
    cells, reps = {}, {}
    for m in LLMS:
        c = get(m, "C")
        vc = c.valid.to_numpy()
        lc = np.full(len(ids), np.nan)
        lc[vc] = item_loss(y[vc], c[vc])
        sk = 1 - np.nanmean(lc) / lp.mean()
        skr = 1 - ((W * vc) @ np.nan_to_num(lc) / (W @ vc.astype(float))) / ((W @ lp) / W.sum(1))
        cells[(m, "Legal", "pinball_skill")] = {"estimate": sk, "ci": ci(skr), "p_holm": np.nan, "n": int(vc.sum())}
        cells[(m, "Legal", "ground_C_vs_CS")], _ = grounding(get, y, cl, m)
        if m in GENERAL:  # footer replicates: all 1,000 items (the 10 general LLMs are valid on all of them at C and CS)
            cs = get(m, "CS")
            assert vc.all() and cs.valid.all(), m
            lcs = item_loss(y, cs)
            reps[m] = (1 - (W @ lc) / (W @ lp), ((W @ lcs) - (W @ lc)) / (W @ lcs))
    # excess ranking skill: one permutation stream over the 20 baselines in this order
    rng = np.random.default_rng(SEED)
    rows = []
    for name, (m, c) in [(m, (m, "C")) for m in LLMS] + [(b, (cid, cid.split("@")[1][0])) for b, cid in LEGAL_NONLLM]:
        g = get(m, c)
        v = g.valid.to_numpy()
        x, yy, st = g.p50.to_numpy(float)[v], y[v], strata[v]
        obs = spearman_legal(x, yy)
        null = perm_null(x, yy, st, rng, spearman_legal)
        pt = obs - null.mean()
        exc, _ = excess_boot(x, yy, st, cl[v])
        lo, hi = ci(exc)
        rows.append({"name": name, "estimate": pt, "ci": (2 * pt - hi, 2 * pt - lo), "p": (1 + (null >= obs).sum()) / (1 + N_PERM),
                     "n": int(v.sum())})
    for r, h in zip(rows, holm([r["p"] for r in rows])):
        if r["name"] in LLMS:
            cells[(r["name"], "Legal", "excess_spearman")] = {"estimate": r["estimate"], "ci": r["ci"], "p_holm": h, "n": r["n"]}
    return cells, reps


# ---------------------------------------------------------------- Software
def software(data: Path):
    d = data / "software"
    items = pd.read_csv(d / "test_items.csv").set_index("item_id").sort_index()
    ids = items.index
    y = items.y.to_numpy(float)
    proj = items.project.to_numpy()
    art = items.artefact_actual_equals_estimate.astype(bool).to_numpy()
    llm = pd.read_csv(d / "predictions_llm.csv")
    nl = pd.read_csv(d / "predictions_nonllm.csv").assign(valid=True)
    P = {k: g.set_index("item_id").reindex(ids) for k, g in llm.groupby(["model", "condition"])}
    P |= {(b, "C"): g.set_index("item_id").reindex(ids) for b, g in nl.groupby("baseline")}

    def get(m, c):
        g = P[(m, c)]
        return g.assign(valid=g.valid.fillna(False).astype(bool))

    prior = get("Hier. prior", "C")
    cells, reps = {}, {}
    for m in LLMS:
        c = get(m, "C")
        v = c.valid.to_numpy()
        lm, lp = item_loss(y[v], c[v]), item_loss(y[v], prior[v])
        W = boot_weights(proj[v])
        skr = 1 - (W @ lm) / (W @ lp)
        cells[(m, "Software", "pinball_skill")] = {"estimate": 1 - lm.mean() / lp.mean(), "ci": ci(skr), "p_holm": np.nan, "n": int(v.sum())}
        cells[(m, "Software", "ground_C_vs_CS")], greps = grounding(get, y, proj, m)
        if m in GENERAL:
            reps[m] = (skr, greps)
    # excess ranking skill: one permutation stream per run, over the baselines in the paper's order, each on all issues and then on
    # the issues without the actual-equals-estimate artefact (the second pass only advances the stream; its results are not in Table 2)
    for run, models in (("primary", GENERAL), ("with legal-domain LLMs", LLMS)):
        rng = np.random.default_rng(SEED)
        rows = []
        for m in models + SW_NONLLM:
            for subset in ("all", "excl_artefact"):
                g = get(m, "C")
                v = g.valid.to_numpy() & (np.ones(len(ids), bool) if subset == "all" else ~art)
                x, yy, st = g.p50.to_numpy(float)[v], y[v], proj[v]
                null = perm_null(x, yy, st, rng, spearman_software)
                if subset == "all":
                    exc, (o1, n1) = excess_boot(x, yy, st, st)
                    lo, hi = ci(exc)
                    pt = o1 - n1
                    rows.append({"name": m, "estimate": pt, "ci": (2 * pt - hi, 2 * pt - lo), "p": (1 + (null >= o1).sum()) / (1 + N_PERM),
                                 "n": int(v.sum())})
        for r, h in zip(rows, holm([r["p"] for r in rows])):
            if (run == "primary" and r["name"] in GENERAL) or (run != "primary" and r["name"] in LEGAL_LLMS):
                cells[(r["name"], "Software", "excess_spearman")] = {"estimate": r["estimate"], "ci": r["ci"], "p_holm": h, "n": r["n"]}
    return cells, reps


# ---------------------------------------------------------------- table
def sp(x, y) -> float:
    return np.nan if np.ptp(x) == 0 or np.ptp(y) == 0 else float(spearmanr(x, y).statistic)


def footer(cells, reps_l, reps_s) -> dict:
    k = len(GENERAL)
    draws = np.random.default_rng(SEED).integers(0, k, size=(N_BOOT, k))
    out = {}
    for dom, R in (("Legal", reps_l), ("Software", reps_s)):
        x = [cells[(m, dom, "pinball_skill")]["estimate"] for m in GENERAL]
        g = [cells[(m, dom, "ground_C_vs_CS")]["estimate"] for m in GENERAL]
        SK, GR = np.column_stack([R[m][0] for m in GENERAL]), np.column_stack([R[m][1] for m in GENERAL])
        out[dom] = (sp(x, g), np.array([sp(SK[b, draws[b]], GR[b, draws[b]]) for b in range(N_BOOT)]))
    bl, bs = out["Legal"][1], out["Software"][1]
    ok = np.isfinite(bl) & np.isfinite(bs)
    return {"rho_legal": out["Legal"][0], "rho_legal_ci": ci(bl[ok]), "rho_software": out["Software"][0], "rho_software_ci": ci(bs[ok]),
            "delta_rho": out["Software"][0] - out["Legal"][0], "delta_rho_ci": ci((bs - bl)[ok])}


def table2(data) -> tuple[pd.DataFrame, dict]:
    data = Path(data)
    cl, rl = legal(data)
    cs, rs = software(data)
    cells = cl | cs
    rows = [{"model": m, "domain": dom, "capability": cap, "estimate": c["estimate"], "ci_lo": c["ci"][0], "ci_hi": c["ci"][1],
             "p_holm": c["p_holm"], "holm_significant": (c["p_holm"] < ALPHA) if np.isfinite(c["p_holm"]) else None, "n": c["n"]}
            for (m, dom, cap), c in cells.items()]
    T = pd.DataFrame(rows)
    gen = T[T.model.isin(GENERAL)]
    T["rank_among_10_general"] = gen.groupby(["domain", "capability"]).estimate.rank(ascending=False, method="min")
    return T, footer(cells, rl, rs)


def show(T: pd.DataFrame, F: dict) -> None:
    caps = [("pinball_skill", 100, 1), ("excess_spearman", 1, 2), ("ground_C_vs_CS", 100, 1)]
    head = ["Forecast skill vs prior (%)", "Excess ranking skill (d rho)", "Own vs donor narrative (%)"]
    print("Table 2: cross-domain capabilities (higher is better). + = Holm p < 0.05; [1] / [2] = best / second best among the 10 "
          "general-purpose LLMs.\n")
    print(f"{'':24s}" + "".join(f"{h:>30s}" for h in head))
    print(f"{'Model':24s}" + "".join(f"{'Legal':>15s}{'Software':>15s}" for _ in head))
    idx = T.set_index(["model", "domain", "capability"])
    for gname, ms in GROUPS:
        print(f"-- {gname}")
        line = ""
        for m in ms:
            line = f"{SHORT.get(m, m):24s}"
            for cap, scale, dec in caps:
                for dom in ("Legal", "Software"):
                    r = idx.loc[(m, dom, cap)]
                    v = round(r.estimate * scale, dec) + 0.0  # + 0.0 turns -0.0 into 0.0
                    s = f"{v:.{dec}f}" + ("+" if r.holm_significant == True else "")  # noqa: E712 (numpy bool or None)
                    s += {1: " [1]", 2: " [2]"}.get(int(r.rank_among_10_general) if pd.notna(r.rank_among_10_general) else 0, "")
                    line += f"{s:>15s}"
            print(line)
    print(f"\nAccuracy-grounding association (10 general-purpose LLMs; Spearman of forecast skill and own-vs-donor narrative effect):\n"
          f"  rho_L = {F['rho_legal']:.2f} [{F['rho_legal_ci'][0]:.2f}, {F['rho_legal_ci'][1]:.2f}], "
          f"rho_SW = {F['rho_software']:.2f} [{F['rho_software_ci'][0]:.2f}, {F['rho_software_ci'][1]:.2f}], "
          f"d rho = {F['delta_rho']:.2f} [{F['delta_rho_ci'][0]:.2f}, {F['delta_rho_ci'][1]:.2f}]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--csv", help="also write every cell (estimate, 95%% CI, Holm p, n, rank) to this CSV file")
    a = ap.parse_args()
    T, F = table2(a.data)
    show(T, F)
    if a.csv:
        T.to_csv(a.csv, index=False)
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
