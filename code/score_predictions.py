"""Score legal predictions with the metrics of Tables 1 and 2 of the paper.

Usage:  python code/score_predictions.py --pred my_predictions.csv [--data data] [--state C]

Input: a CSV in the format of data/legal/predictions_llm.csv (model, condition, item_id, p10, p50, p90, valid), for example
the output of code/run_llm_baseline.py or code/nonllm_baselines.py (a `baseline` column is accepted instead of `model`).
Several models in one file are scored separately. Needs numpy, pandas and scipy.

For each model and information state:
  pinball   mean pinball loss (hours; tau = 0.1, 0.5, 0.9) over the matters with a valid answer (Table 1)
  coverage  share of outcomes inside the inclusive [p10, p90] interval
At the model's analysis state (C for LLMs and new models, or --state; the development-selected state for the paper's
non-LLM baselines, as in Table 2):
  skill     forecast skill vs the hierarchical prior (1 - loss / prior loss; prior loss over all 1,000 matters), 95% client-cluster
            bootstrap CI (2,000 replicates)                                                                     (Table 2)
  excess    excess within-stratum Spearman of p50 (observed minus the mean of 1,000 permutations within practice group x
            early-activity strata), basic bootstrap CI, one-sided permutation p                                (Table 2)
Own vs donor evidence (BS->B, CS->C, N->C) is scored when both conditions are present.

Permutations follow the paper: one random stream (seed 20261116) runs over the 20 baselines of the paper in the paper's order
(12 LLMs, then 8 non-LLM baselines). A model of the paper (same name) takes its place in that stream, so the released forecasts
give exactly the values of Table 2; new models follow the 20 baselines in the order of the input file. The permutation p is
reported unadjusted (the paper's Holm adjustment over the 20 baselines is applied by reproduce_table2.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproduce_table2 import (LEGAL_NONLLM, LLMS, N_PERM, SEED, boot_weights, ci, excess_boot, item_loss,  # noqa: E402
                              perm_null, spearman_legal)

ROOT = Path(__file__).resolve().parents[1]
STATES = ["A", "H", "T", "K", "B", "C"]
PAIRS = [("BS", "B"), ("CS", "C"), ("N", "C")]  # (altered evidence, own evidence)
# the paper's permutation stream: (name, state) of the 20 baselines in order
PAPER_STREAM = [(m, "C") for m in LLMS] + [(b, cid.split("@")[1][0]) for b, cid in LEGAL_NONLLM]
PAPER_STATE = dict(PAPER_STREAM)


def frame(g: pd.DataFrame, ids) -> pd.DataFrame:
    g = g.drop_duplicates("item_id").set_index("item_id").reindex(ids)
    return g.assign(valid=g["valid"].eq(True))  # matters missing from the file count as invalid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--state", default="C", help="analysis state of models that are not in the paper (default C)")
    a = ap.parse_args()
    d = a.data / "legal"
    items = pd.read_csv(d / "test_items.csv", dtype={"item_id": str}).set_index("item_id").sort_index()
    ids = items.index
    y = pd.read_csv(d / "test_labels.csv", dtype={"item_id": str}).set_index("item_id").y.loc[ids].to_numpy(float)
    cl = items.client_cluster.to_numpy()
    strata = (items.practice_group.astype(str) + "|" + items.early_bin.astype(str)).to_numpy()
    llm = pd.read_csv(d / "predictions_llm.csv", dtype={"item_id": str})
    nl = pd.read_csv(d / "predictions_nonllm.csv", dtype={"item_id": str})
    prior = nl[nl.config_id == "sup:prior_hier@A"].set_index("item_id").loc[ids]
    lp = item_loss(y, prior)
    W = boot_weights(cl)

    P = pd.read_csv(a.pred, dtype={"item_id": str})
    if "model" not in P and "baseline" in P:
        P = P.rename(columns={"baseline": "model"})
    unknown = set(P.item_id) - set(ids)
    if unknown:
        raise SystemExit(f"{len(unknown)} item_ids are not test matters, e.g. {sorted(unknown)[:3]}")
    P["valid"] = P["valid"].astype(str).str.lower().eq("true") & P[["p10", "p50", "p90"]].notna().all(axis=1)
    models = {m: {c: frame(g, ids) for c, g in G.groupby("condition")} for m, G in P.groupby("model", sort=False)}
    state = {m: PAPER_STATE.get(m, a.state) for m in models}

    # excess Spearman: the paper's stream, input forecasts in place of the released ones for models of the paper
    released = {(m, "C"): frame(g, ids) for m, g in llm[llm.condition == "C"].groupby("model")}
    released |= {(b, cid.split("@")[1][0]): frame(nl[nl.config_id == cid], ids) for b, cid in LEGAL_NONLLM}
    stream = [(m, s, models[m][s] if m in models and s in models[m] else released[(m, s)], m in models) for m, s in PAPER_STREAM]
    stream += [(m, state[m], models[m][state[m]], True) for m in models if m not in PAPER_STATE and state[m] in models[m]]
    rng = np.random.default_rng(SEED)
    excess = {}
    for m, s, g, wanted in stream:
        v = g.valid.to_numpy()
        x, yy, st = g.p50.to_numpy(float)[v], y[v], strata[v]
        obs = spearman_legal(x, yy)
        null = perm_null(x, yy, st, rng, spearman_legal)  # always drawn, so the stream stays in the paper's order
        if wanted:
            pt = obs - null.mean()
            exc, _ = excess_boot(x, yy, st, cl[v])
            lo, hi = ci(exc)
            excess[m] = (pt, 2 * pt - hi, 2 * pt - lo, obs, (1 + (null >= obs).sum()) / (1 + N_PERM))

    for m, get in models.items():
        print(f"\n== {m}")
        rows = []
        for c in [s for s in STATES if s in get] + [s for s in get if s not in STATES]:
            g = get[c]
            v = g.valid.to_numpy()
            yy = y[v]
            cov = float(np.mean((yy >= g.p10.to_numpy(float)[v]) & (yy <= g.p90.to_numpy(float)[v]))) if v.any() else np.nan
            rows.append({"condition": c, "n_valid": int(v.sum()), "pinball": item_loss(yy, g[v]).mean() if v.any() else np.nan,
                         "coverage_80": cov})
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        s = state[m]
        if s not in get:
            print(f"(no forecasts at state {s}: skill and excess Spearman not computed)")
            continue
        g = get[s]
        v = g.valid.to_numpy()
        lc = np.zeros(len(ids))
        lc[v] = item_loss(y[v], g[v])
        sk = 1 - lc[v].mean() / lp.mean()
        skr = 1 - ((W * v) @ lc / (W @ v.astype(float))) / ((W @ lp) / W.sum(1))
        lo, hi = ci(skr)
        print(f"forecast skill vs Hier. prior at {s}: {100 * sk:+.1f}% [{100 * lo:+.1f}, {100 * hi:+.1f}]  (n = {v.sum()})")
        pt, lo, hi, obs, p = excess[m]
        print(f"excess Spearman at {s}: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}], observed {obs:.3f}, one-sided p = {p:.4f} (unadjusted)")
        for alt, own in PAIRS:
            if alt in get and own in get:
                ok = get[alt].valid.to_numpy() & get[own].valid.to_numpy()
                la, lo_ = item_loss(y[ok], get[alt][ok]), item_loss(y[ok], get[own][ok])
                Wk = boot_weights(cl[ok])
                r = ((Wk @ la) - (Wk @ lo_)) / (Wk @ la)
                lo, hi = ci(r)
                print(f"own vs altered evidence {alt}->{own}: {100 * (la.mean() - lo_.mean()) / la.mean():+.1f}% [{100 * lo:+.1f}, {100 * hi:+.1f}]"
                      f"  (n = {ok.sum()})")


if __name__ == "__main__":
    main()
