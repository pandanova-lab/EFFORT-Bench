"""Reproduce Table 1 of the paper (mean pinball loss, hours; lower is better) from the released files.

Usage:  python code/reproduce_table1.py [--data data]
Needs only numpy and pandas.

Metric: mean pinball loss over the quantile levels 0.1, 0.5 and 0.9, averaged over the 1,000 test matters.
- LLMs: each model is scored on the matters where its answer for that state could be parsed (valid == True).
- Non-LLM baselines: where a baseline has no fit for a state, Table 1 reuses the prediction of a model fitted at a
  lower-information state ("carried"; CARRY below lists every such cell and its source state). Note: kNN at C reuses the
  T fit (the dev-selected representative), not the B fit. Timing-only and composition-only controls are reported only
  for their own state (T and K).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STATES = ["A", "H", "T", "K", "B", "C"]
# (baseline, state) -> state whose fitted prediction is reused in Table 1
CARRY = {**{("Hier. prior", s): "A" for s in "HTKBC"}, ("Progress", "K"): "H", ("Progress", "B"): "T", ("Progress", "C"): "T",
         ("Linear QR", "C"): "B", ("LightGBM", "C"): "B", ("CatBoost", "C"): "B", ("Hurdle", "C"): "B", ("kNN (k=20)", "C"): "T",
         **{("TF-IDF text", s): "A" for s in "HTK"}}
LLM_ORDER = ["GPT-5.5", "Gemini 3.1 Flash-Lite", "GPT-4o-mini", "Claude Haiku 5.5", "Qwen3-8B", "Qwen3-32B", "Gemma-3-27B",
             "GPT-oss-20B", "Llama-3.3-70B", "Mistral-7B", "GLM-5.3-FlashX-Legal", "SaulLM-7B"]
NONLLM_ORDER = ["Linear QR", "LightGBM", "CatBoost", "Hurdle", "TF-IDF text", "kNN (k=20)", "Hier. prior", "Progress",
                "Timing-only", "Comp.-only"]


def pinball_mean(y: np.ndarray, p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> float:
    """Mean over matters of the average pinball loss at tau = 0.1, 0.5, 0.9."""
    loss = 0.0
    for tau, q in ((0.1, p10), (0.5, p50), (0.9, p90)):
        d = y - q
        loss += np.mean(np.maximum(tau * d, (tau - 1) * d))
    return float(loss / 3)


def score(pred: pd.DataFrame, y: pd.Series) -> float:
    pred = pred[pred["valid"]]
    yy = y.loc[pred["item_id"]].to_numpy(float)
    return pinball_mean(yy, *(pred[q].to_numpy(float) for q in ("p10", "p50", "p90")))


def table1(data: Path) -> pd.DataFrame:
    data = Path(data)
    y = pd.read_csv(data / "legal/test_labels.csv", dtype={"item_id": str}).set_index("item_id")["y"]
    llm = pd.read_csv(data / "legal/predictions_llm.csv", dtype={"item_id": str})
    nl = pd.read_csv(data / "legal/predictions_nonllm.csv", dtype={"item_id": str})
    rows = {}
    for m in LLM_ORDER:
        g = llm[llm["model"] == m]
        rows[m] = {c: score(g[g["condition"] == c], y) for c in STATES}
    for b in NONLLM_ORDER:
        g = nl[nl["baseline"] == b]
        own = {c: score(g[g["condition"] == c], y) for c in STATES if (g["condition"] == c).any()}
        rows[b] = {c: own[c] if c in own else own[CARRY[(b, c)]] if (b, c) in CARRY else np.nan for c in STATES}
    return pd.DataFrame.from_dict(rows, orient="index")[STATES]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[1] / "data"))
    a = ap.parse_args()
    t = table1(Path(a.data))
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 120):
        print("Table 1: mean pinball loss (hours; lower is better). Blank = not applicable.\n")
        print(t.to_string(na_rep=""))


if __name__ == "__main__":
    main()
