"""Non-LLM baselines of EFFORT-Bench (legal task): implementations with the development-selected configurations of the paper.

Families (Table 1 names): Linear QR, LightGBM, CatBoost, Hurdle, TF-IDF text, kNN (k=20), Hier. prior, Progress, and the
Timing-only / Comp.-only controls (CatBoost on early workload + timing / composition features only).
Every model predicts the 10th, 50th and 90th percentiles of team hours on days 31-365 from information available at day 30.
Models are fitted on the training split only; configurations were selected on the development split (SELECTED below lists the
selected value of every tuned setting; the grids searched are in GRIDS).

Usage:
  python code/nonllm_baselines.py --train train_features.csv --test test_features.csv --out predictions.csv [--models ...]

Input: one row per matter, with the columns below (`label_hours` only in the training table). build_entry_features() computes
the day 0-30 columns from the time entries of a matter (one row per entry: item_id, day, timekeeper_id, timekeeper_title, hours,
task code, narrative), and description_text() normalises the opening description.
  opening fields (CATEGORICAL)  ClientNum, MRA, CRL, ARBM (client and responsible-role codes), AOL2, AOL3 (area-of-law codes),
                                PracticeGroup, marrange (fee arrangement code), Currency
  calendar (CALENDAR)           open_year, open_month
  client history (HISTORY)      client_hist_n, client_hist_median_hours, client_hist_mean_log_hours: number, median hours and mean
                                log hours (floor 0.1) of the client's earlier matters whose 12-month window ended before day 0
  day 0-30 (CONTROL_FEATURES,   see build_entry_features
            EARLY_SUMMARY)
  horizon_start                 date of day 0 (kNN uses only training matters whose day-365 window closed before the target's day 30)
  desc_text, narr_text          normalised description; narrative block of the day 0-30 entries (TF-IDF text model)
Output columns: baseline, config_id, condition, item_id, p10, p50, p90, valid (the format of data/legal/predictions_nonllm.csv).

The released test tables omit the client, role and task codes and the client history, and the training and development
splits are not part of the release; these implementations therefore run on data prepared in the schema above.
Dependencies: numpy, pandas, scikit-learn, lightgbm, catboost (versions used for the paper: numpy 2.2.6, pandas 2.3.3,
scikit-learn 1.7.2, lightgbm 4.7.0, catboost 1.2.8).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

TAUS = (0.1, 0.5, 0.9)
SEED = 20261116           # CatBoost, TruncatedSVD
LOG_FLOOR = 0.1           # log(max(hours, 0.1)) target of the LightGBM / CatBoost models
LGB_PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, cat_smooth=10, cat_l2=10, min_data_per_group=50, max_cat_threshold=64,
                  random_state=0, deterministic=True, force_row_wise=True, n_jobs=4, verbose=-1)

CATEGORICAL = ["ClientNum", "MRA", "CRL", "ARBM", "AOL2", "AOL3", "PracticeGroup", "marrange", "Currency"]
CALENDAR = ["open_year", "open_month"]
HISTORY = ["client_hist_n", "client_hist_median_hours", "client_hist_mean_log_hours"]
CONTROL_H = ["early_entry_count", "early_hours", "early_active_days"]
CONTROL_T = ["early_first_day", "early_last_day", "early_hours_d0_6", "early_hours_d7_13", "early_hours_d14_20", "early_hours_d21_30",
             "early_max_gap_days"]
CONTROL_K = ["early_tk_count", "early_role_partner_share", "early_role_counsel_share", "early_role_associate_share",
             "early_role_paralegal_share", "early_role_other_share", "early_task_distinct"]
CONTROL_FEATURES = list(dict.fromkeys(CONTROL_H + CONTROL_T + CONTROL_K))
PHASES = ("L100", "L200", "L300", "L400", "L500")
EARLY_SUMMARY = ["early_coded_share", *(f"early_{p}_share" for p in PHASES), "early_other_coded_share"]
ROLE_PATTERNS = (("partner", r"partner|\bfsp\b|equity|principal"), ("counsel", r"counsel"),
                 ("associate", r"associate|trainee|solicitor|lawyer|attorney"),
                 ("paralegal", r"paralegal|legal assistant|clerk|analyst|specialist|secretary"))
NARR_CHARS = 6000         # narrative block cap (characters), as in the state-C prompt
STRUCTURED = CATEGORICAL + CALENDAR + HISTORY
# information state -> feature set (Tonly / Konly: the dedicated timing-only and composition-only controls)
FEATURE_SETS = {"A": STRUCTURED, "H": STRUCTURED + CONTROL_H, "T": STRUCTURED + CONTROL_H + CONTROL_T,
                "K": STRUCTURED + CONTROL_H + CONTROL_K + EARLY_SUMMARY, "B": STRUCTURED + CONTROL_FEATURES + EARLY_SUMMARY,
                "Tonly": CONTROL_H + CONTROL_T, "Konly": CONTROL_H + CONTROL_K + EARLY_SUMMARY}
LIN_CATS = ["PracticeGroup", "marrange", "Currency", "AOL2", "AOL3"]   # one-hot encoded in the linear model

GRIDS = {"prior_hier": {"kappa": [5, 20, 50, 200]}, "linear_qr": {"alpha": [1e-4, 1e-3, 1e-2]},
         "catboost": {"depth": [4, 6], "lr": [0.03, 0.1]}, "knn": {"k": [1, 5, 20]}, "text": {"svd": [50, 150]},
         "progress": {"rule": {"H": ["lin"], "T": ["lin", "span", "recent10", "recent17", "ewma"]}}}
# config_id -> (Table 1 name, family, fitted state, development-selected configuration)
SELECTED = {
    "sup:linear_qr@A": ("Linear QR", "linear_qr", "A", {"alpha": 1e-3}),
    "sup:linear_qr@H": ("Linear QR", "linear_qr", "H", {"alpha": 1e-3}),
    "sup:linear_qr@T": ("Linear QR", "linear_qr", "T", {"alpha": 1e-3}),
    "sup:linear_qr@K": ("Linear QR", "linear_qr", "K", {"alpha": 1e-3}),
    "sup:linear_qr@B": ("Linear QR", "linear_qr", "B", {"alpha": 1e-3}),
    **{f"sup:lgbm@{s}": ("LightGBM", "lgbm", s, {}) for s in "AHTKB"},
    **{f"sup:catboost@{s}": ("CatBoost", "catboost", s, {"depth": 4, "lr": 0.03}) for s in "AHTKB"},
    "sup:hurdle@T": ("Hurdle", "hurdle", "T", {}),
    "sup:hurdle@B": ("Hurdle", "hurdle", "B", {}),
    **{f"sup:text@{s}": ("TF-IDF text", "text", s, {"svd": 50}) for s in "ABC"},
    **{f"sup:knn@{s}[k=20]": ("kNN (k=20)", "knn", s, {"k": 20}) for s in "AHTKB"},
    "sup:prior_hier@A": ("Hier. prior", "prior_hier", "A", {"kappa": 20}),
    "sup:progress@H": ("Progress", "progress", "H", {"rule": "lin"}),
    "sup:progress@T": ("Progress", "progress", "T", {"rule": "ewma"}),
    "sup:catboost@Tonly": ("Timing-only", "catboost", "Tonly", {"depth": 4, "lr": 0.03}),
    "sup:catboost@Konly": ("Comp.-only", "catboost", "Konly", {"depth": 4, "lr": 0.03}),
}


# ---------------------------------------------------------------- input preparation
def description_text(s) -> str:
    """Opening description with [MASK] removed, lower case, whitespace collapsed."""
    return re.sub(r"\s+", " ", re.sub(r"\[MASK\]", " ", s).lower()).strip() if isinstance(s, str) else ""


def narrative_block(days, narratives) -> str:
    """The day 0-30 narratives as shown in the state-C prompt (day order, capped at NARR_CHARS characters)."""
    pairs = sorted(zip(days, narratives), key=lambda x: int(x[0]))
    lines, used, cut = [], 0, 0
    for day, txt in pairs:
        t = f"- Day {int(day)}: {(txt if isinstance(txt, str) else '').strip()}"
        if used + len(t) + 1 > NARR_CHARS:
            cut = len(pairs) - len(lines)
            break
        lines.append(t)
        used += len(t) + 1
    b = "\n\nNarratives of the time entries on days 0-30, in day order (some words are masked as [MASK]):\n" + "\n".join(lines)
    return b + (f"\n- ({cut} later narratives omitted for length)" if cut else "")


def build_entry_features(entries: pd.DataFrame) -> pd.DataFrame:
    """Day 0-30 features per matter from its time entries (day 0 = start of work; only entries with 0 <= day <= 30).

    entries: item_id, day, hours, timekeeper_title, task (task code such as L120; empty if none), narrative, and optionally
    timekeeper_id (early_tk_count = distinct timekeepers with hours > 0; 0 if the column is absent).
    Entries are taken in the order given within a day (the paper ordered them by entry ID). Matters without entries need a row
    of zeros (early_first_day / early_last_day = -1), which the caller adds."""
    rows = []
    phase_re = re.compile(r"^L([1-5])\d{2}")
    for key, g in entries.groupby("item_id", sort=False):
        g = g.iloc[np.argsort(g["day"].to_numpy(int), kind="stable")]
        hrs, days = g["hours"].to_numpy(float), g["day"].to_numpy(int)
        tot, ud = float(hrs.sum()), np.unique(days)
        tasks = [str(t).upper() if isinstance(t, str) and t.strip() and t.lower() != "none" else None for t in g["task"]]
        r = {"item_id": key, "early_entry_count": len(g), "early_hours": tot, "early_active_days": len(ud),
             "early_first_day": int(days.min()), "early_last_day": int(days.max()),
             "early_max_gap_days": int(np.diff(ud).max()) if len(ud) > 1 else 0,
             "early_task_distinct": len({t for t in tasks if t})}
        for a, b in ((0, 6), (7, 13), (14, 20), (21, 30)):
            r[f"early_hours_d{a}_{b}"] = float(hrs[(days >= a) & (days <= b)].sum())
        roles = {k: 0.0 for k, _ in ROLE_PATTERNS} | {"other": 0.0}
        for t, h in zip(g["timekeeper_title"], hrs):
            t = str(t if isinstance(t, str) else "").lower()
            roles[next((k for k, p in ROLE_PATTERNS if re.search(p, t)), "other")] += h
        for k, v in roles.items():
            r[f"early_role_{k}_share"] = v / tot if tot > 0 else 0.0
        r["early_tk_count"] = int(g.loc[g["hours"] > 0, "timekeeper_id"].nunique()) if "timekeeper_id" in g else 0
        n = len(g)
        ph = [f"L{m.group(1)}00" if t and (m := phase_re.match(t)) else None for t in tasks]
        r["early_coded_share"] = sum(t is not None for t in tasks) / n
        for p in PHASES:
            r[f"early_{p}_share"] = sum(x == p for x in ph) / n
        r["early_other_coded_share"] = sum(t is not None and x is None for t, x in zip(tasks, ph)) / n
        r["narr_text"] = narrative_block(days, g["narrative"].tolist())
        rows.append(r)
    return pd.DataFrame(rows, columns=["item_id", *CONTROL_FEATURES, *EARLY_SUMMARY, "narr_text"])


# ---------------------------------------------------------------- helpers
def log_hours(y):
    return np.log(np.maximum(np.asarray(y, float), LOG_FLOOR))


def sortq(q):
    """Sort the three quantiles per matter (no crossing)."""
    return tuple(np.sort(np.vstack([np.asarray(x, float) for x in q]), axis=0))


def lgb_frames(fit, frames, cols):
    """LightGBM inputs: categoricals with the training levels (unseen levels -> missing), numerics as float."""
    out = [fit[cols].copy()] + [f[cols].copy() for f in frames]
    for c in cols:
        if c in CATEGORICAL:
            levels = pd.Index(fit[c].dropna().unique())
            for x, src in zip(out, [fit, *frames]):
                x[c] = pd.Categorical(src[c], categories=levels)
        else:
            for x in out:
                x[c] = pd.to_numeric(x[c]).astype(float)
    return out[0], out[1:]


def lgb_quantile_models(X, y, cols, alphas=TAUS):
    import lightgbm as lgb
    cats = [c for c in cols if c in CATEGORICAL]
    return [lgb.LGBMRegressor(objective="quantile", alpha=a, **LGB_PARAMS).fit(X, log_hours(y), categorical_feature=cats) for a in alphas]


class NumPrep:
    """Numeric features for the linear and kNN models: signed log1p, missing indicators, standardisation (+ one-hot)."""

    def __init__(self, cols, onehot=False):
        self.num = [c for c in cols if c not in CATEGORICAL]
        self.cat = [c for c in cols if c in LIN_CATS] if onehot else []

    def _raw(self, d):
        X = d[self.num].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        return np.sign(X) * np.log1p(np.abs(X))

    def _fill(self, X):
        return np.hstack([np.nan_to_num(X, nan=0.0), np.isnan(X[:, self.nan_cols]).astype(float)])

    def fit(self, d):
        from sklearn.preprocessing import OneHotEncoder
        X = self._raw(d)
        self.nan_cols = np.flatnonzero(np.isnan(X).any(0))
        X = self._fill(X)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        if self.cat:
            self.ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False).fit(d[self.cat].astype(str))
        return self

    def transform(self, d):
        X = (self._fill(self._raw(d)) - self.mu) / self.sd
        return np.hstack([X, self.ohe.transform(d[self.cat].astype(str))]) if self.cat else X


# ---------------------------------------------------------------- families: fit(train, state, cfg) -> predict(frame) -> (p10, p50, p90)
def fit_prior_hier(fit, state, cfg):
    """Quantiles of log1p hours by practice group, shrunk to the global quantiles, then by client, shrunk to the group (kappa)."""
    kap, ly = cfg["kappa"], np.log1p(fit.label_hours.to_numpy(float))
    g = np.quantile(ly, TAUS)

    def table(col):
        grp = pd.DataFrame({"k": fit[col].astype(str).to_numpy(), "y": ly}).groupby("k").y
        return {k: (len(v), np.quantile(v.to_numpy(), TAUS)) for k, v in grp}
    tp, tc = table("PracticeGroup"), table("ClientNum")

    def pred(d):
        out = np.zeros((3, len(d)))
        for i, (p, c) in enumerate(zip(d.PracticeGroup.astype(str), d.ClientNum.astype(str))):
            n_p, q_p = tp.get(p, (0, g))
            P = (n_p * q_p + kap * g) / (n_p + kap)
            n_c, q_c = tc.get(c, (0, P))
            out[:, i] = (n_c * q_c + kap * P) / (n_c + kap)
        return sortq(np.expm1(out))
    return pred


def progress_rate(d, rule):
    """Projected days 31-365 hours from the day 0-30 burn rate (335 remaining days)."""
    h = d.early_hours.to_numpy(float)
    if rule == "lin":
        return h * 335 / 31
    if rule == "span":
        first = d.early_first_day.to_numpy(float)
        return np.where(first >= 0, h / (31 - np.clip(first, 0, 30)), 0.0) * 335
    if rule == "recent10":
        return d.early_hours_d21_30.to_numpy(float) / 10 * 335
    if rule == "recent17":
        return (d.early_hours_d14_20.to_numpy(float) + d.early_hours_d21_30.to_numpy(float)) / 17 * 335
    if rule == "ewma":
        rates = [d[f"early_hours_d{a}_{b}"].to_numpy(float) / n for (a, b), n in (((0, 6), 7), ((7, 13), 7), ((14, 20), 7), ((21, 30), 10))]
        w = np.array([0.125, 0.25, 0.5, 1.0])
        return sum(wi * r for wi, r in zip(w, rates)) / w.sum() * 335
    raise ValueError(rule)


def fit_progress(fit, state, cfg):
    """Projection times empirical quantiles of outcome / projection within projection quintiles (zero projection: outcome quantiles)."""
    rule = cfg["rule"]
    y, r = fit.label_hours.to_numpy(float), progress_rate(fit, rule)
    q0 = np.quantile(y[r <= 0], TAUS) if (r <= 0).any() else np.quantile(y, TAUS)
    pos = r > 0
    edges = np.quantile(r[pos], [0.2, 0.4, 0.6, 0.8])
    b = np.digitize(r[pos], edges)
    ratio = y[pos] / r[pos]
    qb = {k: np.quantile(ratio[b == k], TAUS) for k in range(5)}

    def pred(d):
        rr = progress_rate(d, rule)
        out = np.tile(q0[:, None], (1, len(d))).astype(float)
        p = rr > 0
        bb = np.digitize(rr[p], edges)
        out[:, p] = np.vstack([rr[p] * np.array([qb[k][j] for k in bb]) for j in range(3)])
        return sortq(out)
    return pred


def fit_linear_qr(fit, state, cfg):
    from sklearn.linear_model import QuantileRegressor
    prep = NumPrep(FEATURE_SETS[state], onehot=True).fit(fit)
    X, ly = prep.transform(fit), np.log1p(fit.label_hours.to_numpy(float))
    ms = [QuantileRegressor(quantile=t, alpha=cfg["alpha"], solver="highs").fit(X, ly) for t in TAUS]
    return lambda d: sortq([np.clip(np.expm1(m.predict(prep.transform(d))), 0, None) for m in ms])


def fit_lgbm(fit, state, cfg):
    cols, y = FEATURE_SETS[state], fit.label_hours.to_numpy(float)
    Xf, _ = lgb_frames(fit, [], cols)
    ms = lgb_quantile_models(Xf, y, cols)

    def pred(d):
        _, (X,) = lgb_frames(fit, [d], cols)
        return sortq([np.exp(m.predict(X)) for m in ms])
    return pred


def fit_catboost(fit, state, cfg):
    from catboost import CatBoostRegressor
    cols = FEATURE_SETS[state]
    cats = [c for c in cols if c in CATEGORICAL]

    def X(d):
        x = d[cols].copy()
        for c in cols:
            x[c] = x[c].astype(str).fillna("NA") if c in cats else pd.to_numeric(x[c], errors="coerce").astype(float)
        return x
    m = CatBoostRegressor(loss_function="MultiQuantile:alpha=0.1,0.5,0.9", iterations=600, depth=cfg["depth"], learning_rate=cfg["lr"],
                          random_seed=SEED, verbose=0, thread_count=4, allow_writing_files=False)
    m.fit(X(fit), log_hours(fit.label_hours), cat_features=cats)
    return lambda d: sortq(np.exp(np.asarray(m.predict(X(d))).T))


def fit_hurdle(fit, state, cfg):
    """P(any further work) from a logistic model on early workload and timing; positive-outcome quantiles from LightGBM on a
    0.05-0.95 grid; the two combined into the unconditional 10th / 50th / 90th percentiles."""
    from sklearn.linear_model import LogisticRegression
    cols, y = FEATURE_SETS[state], fit.label_hours.to_numpy(float)
    num = CONTROL_H + CONTROL_T
    Z = lambda d: np.log1p(d[num].clip(lower=0).to_numpy(float))  # noqa: E731
    mu, sd = Z(fit).mean(0), Z(fit).std(0) + 1e-9
    lr = LogisticRegression(max_iter=2000).fit((Z(fit) - mu) / sd, (y > 0).astype(int))
    pos, grid = y > 0, np.round(np.arange(0.05, 0.96, 0.05), 2)

    def pred(d):
        Xf, (Xd,) = lgb_frames(fit, [d], cols)
        ms = lgb_quantile_models(Xf[pos], y[pos], cols, grid)
        cq = np.sort(np.vstack([np.exp(m.predict(Xd)) for m in ms]), axis=0)
        p = lr.predict_proba((Z(d) - mu) / sd)[:, 1]
        out = []
        for t in TAUS:
            lvl = (t - (1 - p)) / np.maximum(p, 1e-6)
            out.append(np.array([np.interp(v, grid, cq[:, i]) if v > 0 else 0.0 for i, v in enumerate(lvl)]))
        return sortq(out)
    return pred


def fit_knn(fit, state, cfg):
    """Quantiles of the outcomes of the k nearest training matters whose outcome window closed before the target's day 30."""
    k, prep = cfg["k"], NumPrep(FEATURE_SETS[state]).fit(fit)
    Xf, yf = prep.transform(fit), fit.label_hours.to_numpy(float)
    hsf = pd.to_datetime(fit.horizon_start).to_numpy("datetime64[D]")

    def pred(d):
        Xd, hsd = prep.transform(d), pd.to_datetime(d.horizon_start).to_numpy("datetime64[D]")
        out, nf = np.zeros((3, len(d))), (Xf ** 2).sum(1)
        for s in range(0, len(d), 500):
            xd = Xd[s:s + 500]
            D = (xd ** 2).sum(1)[:, None] + nf[None, :] - 2 * xd @ Xf.T
            ok = hsf[None, :] + np.timedelta64(365, "D") < hsd[s:s + 500, None] + np.timedelta64(30, "D")
            D = np.where(ok, D, np.inf)
            nn = np.argsort(D, axis=1, kind="stable")[:, :k]
            if not np.isfinite(np.take_along_axis(D, nn, 1)).all():
                raise RuntimeError("time-valid pool smaller than k")
            out[:, s:s + 500] = np.quantile(yf[nn], TAUS, axis=1)
        return sortq(out)
    return pred


def fit_text(fit, state, cfg):
    """TF-IDF (word uni- and bigrams) -> TruncatedSVD of the description (and, at C, of the narrative block), added to the A
    (state A) or B structured features of a LightGBM quantile model."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    cols = FEATURE_SETS["A" if state == "A" else "B"]
    fields = ["desc_text"] + (["narr_text"] if state == "C" else [])
    enc = {}
    for f in fields:
        v = TfidfVectorizer(token_pattern=r"(?u)\b[a-z][a-z]+\b", lowercase=True, ngram_range=(1, 2), min_df=5, max_features=50000,
                            sublinear_tf=True)
        Z = v.fit_transform(fit[f])
        enc[f] = (v, TruncatedSVD(n_components=min(cfg["svd"], Z.shape[1] - 1), random_state=SEED).fit(Z))

    def X(d):
        _, (x,) = lgb_frames(fit, [d], cols)
        x = x.reset_index(drop=True)
        for f in fields:
            v, svd = enc[f]
            Z = svd.transform(v.transform(d[f]))
            x = pd.concat([x, pd.DataFrame(Z, columns=[f"{f}_svd{i}" for i in range(Z.shape[1])])], axis=1)
        return x
    ms = lgb_quantile_models(X(fit), fit.label_hours.to_numpy(float), cols)
    return lambda d: sortq([np.exp(m.predict(X(d))) for m in ms])


FAMILIES = {"prior_hier": fit_prior_hier, "progress": fit_progress, "linear_qr": fit_linear_qr, "lgbm": fit_lgbm,
            "catboost": fit_catboost, "hurdle": fit_hurdle, "knn": fit_knn, "text": fit_text}


def predict(train: pd.DataFrame, test: pd.DataFrame, config_ids=None, log=print) -> pd.DataFrame:
    """Fit each selected configuration on `train` and predict `test`; returns rows in the release format."""
    train = train.reset_index(drop=True).assign(desc_text=lambda d: d.desc_text.fillna(""), narr_text=lambda d: d.narr_text.fillna(""))
    test = test.reset_index(drop=True).assign(desc_text=lambda d: d.desc_text.fillna(""), narr_text=lambda d: d.narr_text.fillna(""))
    frames = []
    for cid in config_ids or SELECTED:
        name, fam, state, cfg = SELECTED[cid]
        q = FAMILIES[fam](train, state, cfg)(test)
        frames.append(pd.DataFrame({"baseline": name, "config_id": cid, "condition": {"Tonly": "T", "Konly": "K"}.get(state, state),
                                    "item_id": test.item_id.astype(str).to_numpy(), "p10": q[0], "p50": q[1], "p90": q[2], "valid": True}))
        log(f"{cid}: fitted on {len(train):,} matters, predicted {len(test):,}")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, required=True, help="training features with label_hours (CSV or parquet)")
    ap.add_argument("--test", type=Path, required=True, help="features of the matters to forecast (CSV or parquet)")
    ap.add_argument("--models", nargs="+", choices=list(SELECTED), help="config_ids to run (default: all)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    read = lambda p: pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, dtype={"item_id": str})  # noqa: E731
    train, test = read(a.train), read(a.test)
    print(f"train {len(train):,} matters, test {len(test):,} matters")
    predict(train, test, a.models).to_csv(a.out, index=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
