"""Gate 3B: reproduce Wilson et al. (PRI-T) offline baselines on DEV session pairs only.

Rebuilds the authors' session-pair datasets with their own code
(notebooks/make_T5_optimization_dataset.ipynb, repo commit 844f489) and compares
our no-recalibration, mean-recalibration, supervised and HMM (PRI-T) scores with
the authors' stored test scores for the same DEV-DEV pairs.

Split discipline: the list of pairs is read from the authors' score files by
file name; entries touching VAL, EVAL, ONLINE_HOLDOUT or UNASSIGNED sessions are
dropped before any metric field is read.

Run with the pinned env:  /home/claude/envs/wilson/bin/python -I gate3b_wilson.py --stage linear|hmm
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
WILSON = "/home/claude/envs/nonstationarities_844f489"
DATA = os.path.join(REPO, "data/raw/prit/extracted/PRITpaper2025/T5")
OUT = os.path.join(REPO, "results/v3/gate3b")

sys.path.insert(0, WILSON)
for d in glob.glob(os.path.join(WILSON, "utils", "*")):
    if os.path.isdir(d) and not d.endswith(".ipynb_checkpoints"):
        sys.path.append(d)
sys.path.append(os.path.join(WILSON, "utils", "recalibration", ".ipynb_checkpoints"))

import scipy.stats  # noqa: E402
import sklearn.metrics  # noqa: E402
from preprocess import DataStruct  # noqa: E402

# Only defined in the authors' Jupyter checkpoint copy of recalibration_utils (see log).
from recalibration_utils_checkpoint_shim import get_BlockwiseMeanSubtracted  # noqa: E402
from session_utils import getBlockConstraints, getTrainTest  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

SIGMA = 2
TRAIN_SIZE = 0.5
FIELDS = ["TX", "cursorPos", "targetPos"]
SCALAR_KEYS = [
    "days_apart",
    "R2_score",
    "pearson_r",
    "norecal_R2_score",
    "norecal_pearson_r",
    "meanrecal_R2_score",
    "meanrecal_pearson_r",
    "suprecal_R2_score",
    "suprecal_pearson_r",
]
DATE_RE = re.compile(r"(\d{4})\.(\d{2})\.(\d{2})")


def load_splits():
    with open(os.path.join(REPO, "configs/v3/splits.json")) as fh:
        spec = json.load(fh)["splits"]
    return {k: (dt.date.fromisoformat(v["range"][0]), dt.date.fromisoformat(v["range"][1])) for k, v in spec.items()}


def split_of(datestr, splits):
    d = dt.date(*map(int, datestr.split(".")))
    for k, (lo, hi) in splits.items():
        if lo <= d <= hi:
            return k
    return "UNASSIGNED"


def dev_pairs_and_stored(method="HMM"):
    """Return {(A,B): stored entry} for DEV-DEV pairs only; other entries are discarded unread."""
    splits = load_splits()
    keep = {}
    for f in sorted(glob.glob(os.path.join(DATA, "methods", method, "test", "*.npy"))):
        for e in np.load(f, allow_pickle=True):
            a, b = DATE_RE.findall(os.path.basename(str(e["file"])))[:2]
            a, b = ".".join(a), ".".join(b)
            if split_of(a, splits) == "DEV" and split_of(b, splits) == "DEV":
                keep[(a, b)] = {k: e[k] for k in SCALAR_KEYS if k in e}
    return keep


def session_path(date):
    for sub in ("historical", "new"):
        p = os.path.join(DATA, "raw_data", sub, f"t5.{date}.mat")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(date)


def prep_session(date, constraints):
    path = session_path(date)
    day = DataStruct(path, alignScreens=True, causal_filter=SIGMA)
    blocks = constraints[path]
    d = getTrainTest(day, fields=FIELDS, train_size=TRAIN_SIZE, blocks=blocks, task=None, returnFlattened=True)
    train_x, test_x = get_BlockwiseMeanSubtracted(d["train_TX"], d["test_TX"], concatenate=True)
    tp = day.targetPos_continuous
    return {
        "train_x": train_x,
        "test_x": test_x,
        "train_y": np.concatenate(d["train_targetPos"]) - np.concatenate(d["train_cursorPos"]),
        "test_y": np.concatenate(d["test_targetPos"]) - np.concatenate(d["test_cursorPos"]),
        "train_raw_mean": np.concatenate(d["train_TX"]).mean(axis=0),
        "test_raw": np.concatenate(d["test_TX"]),
        "train_cursor": np.concatenate(d["train_cursorPos"]),
        "screen": (tp[:, 0].min() - 20, tp[:, 0].max() + 20, tp[:, 1].min() - 20, tp[:, 1].max() + 20),
    }


def compact(S, keep_train=False):
    """Fit the session's own decoder and keep only what pair scoring needs (float32)."""
    dec = LinearRegression(fit_intercept=False).fit(S["train_x"], S["train_y"])
    out = {
        "dec": dec,
        "train_raw_mean": S["train_raw_mean"],
        "test_x": S["test_x"].astype(np.float32),
        "test_raw": S["test_raw"].astype(np.float32),
        "test_y": S["test_y"].astype(np.float32),
        "screen": S["screen"],
    }
    if keep_train:
        out.update(train_x=S["train_x"], train_cursor=S["train_cursor"])
    return out


def score(y, p):
    return float(sklearn.metrics.r2_score(y, p)), float(scipy.stats.pearsonr(y.flatten(), p.flatten())[0])


def linear_pair(A, B):
    dA, dB = A["dec"], B["dec"]
    out = {}
    out["norecal"] = score(B["test_y"], dA.predict(B["test_raw"] - A["train_raw_mean"]))
    out["meanrecal"] = score(B["test_y"], dA.predict(B["test_x"]))
    out["suprecal"] = score(B["test_y"], dB.predict(B["test_x"]))
    return out, dA


def hmm_pair(A_decoder, B):
    from hmm_utils import HMMRecalibration

    grid, stay, kappa, infl, expo = 20, 0.999, 2, 70, 0.5
    n = grid**2
    trans = np.eye(n) * stay
    for x in range(n):
        trans[x, np.setdiff1d(np.arange(n), x)] = (1 - stay) / (n - 1)
    x0, x1, y0, y1 = B["screen"]
    X, Y = np.meshgrid(np.linspace(x0, x1, grid), np.linspace(y0, y1, grid))
    targ = np.vstack([np.ravel(X), np.ravel(Y)]).T
    hmm = HMMRecalibration(
        trans, targ, np.zeros((n, 1)) + 1 / n, kappa, adjustKappa=lambda d: 1 / (1 + np.exp(-1 * (d - infl) * expo))
    )
    # Released hmm.py: (1) no return_viterbi_prob argument, although sweep_utils.test_HMM passes one;
    # (2) recalibrate() takes max over axis 0 of a (time x states) array, which cannot run.
    # Local fix: same weighted least squares with the per-timepoint maximum state probability (axis 1).
    dec = copy.deepcopy(A_decoder)
    cur_vel = [dec.predict(B["train_x"])]
    targ_states, p_targ = hmm.predict([B["train_cursor"]], cur_vel)
    max_prob = np.max(p_targ, axis=1)
    pos_err = hmm.targLocs[targ_states.astype("int").flatten(), :] - B["train_cursor"]
    new_dec = dec.fit(B["train_x"], pos_err, max_prob**2)
    return score(B["test_y"], new_dec.predict(B["test_x"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["linear", "hmm"], required=True)
    ap.add_argument("--n_hmm", type=int, default=40)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    np.random.seed(42)  # noqa: NPY002  (mirrors the authors' scripts)
    stored = dev_pairs_and_stored("HMM")
    pairs = sorted(stored)
    dates = sorted({d for p in pairs for d in p})
    constraints = getBlockConstraints(os.path.join(DATA, "raw_data"))
    missing = [d for d in dates if session_path(d) not in constraints]
    assert not missing, f"no block constraints for {missing}"
    t0 = time.time()
    if args.stage == "linear":
        sess = {d: compact(prep_session(d, constraints)) for d in dates}
    prep_s = time.time() - t0

    if args.stage == "linear":
        rows = []
        for a, b in pairs:
            ours, _ = linear_pair(sess[a], sess[b])
            e = stored[(a, b)]
            rows.append(
                {
                    "A": a,
                    "B": b,
                    "days_apart": int(e["days_apart"]),
                    **{f"ours_{k}_R2": v[0] for k, v in ours.items()},
                    **{f"ours_{k}_r": v[1] for k, v in ours.items()},
                    **{f"theirs_{k}_R2": float(e[f"{k}_R2_score"]) for k in ours},
                    **{f"theirs_{k}_r": float(e[f"{k}_pearson_r"]) for k in ours},
                }
            )
        path = os.path.join(OUT, "linear_dev_pairs.json")
    else:
        rng = np.random.default_rng(0)
        sel = [pairs[i] for i in sorted(rng.choice(len(pairs), size=min(args.n_hmm, len(pairs)), replace=False))]
        rows = []
        sess = {}
        for a, b in sel:
            for d, tr in ((a, False), (b, True)):
                if d not in sess or (tr and "train_x" not in sess[d]):
                    sess[d] = compact(prep_session(d, constraints), keep_train=tr)
            if len(sess) > 6:
                for d in [k for k in list(sess) if k not in (a, b)][: len(sess) - 6]:
                    del sess[d]
            t1 = time.time()
            _, dA = linear_pair(sess[a], sess[b])
            r2, r = hmm_pair(dA, sess[b])
            e = stored[(a, b)]
            rows.append(
                {
                    "A": a,
                    "B": b,
                    "days_apart": int(e["days_apart"]),
                    "ours_hmm_R2": r2,
                    "ours_hmm_r": r,
                    "theirs_hmm_R2": float(e["R2_score"]),
                    "theirs_hmm_r": float(e["pearson_r"]),
                    "seconds": time.time() - t1,
                }
            )
        path = os.path.join(OUT, "hmm_dev_pairs.json")
    with open(path, "w") as fh:
        json.dump({"n_pairs": len(rows), "n_sessions": len(dates), "prep_seconds": prep_s, "rows": rows}, fh, indent=1)
    print(path, len(rows), "pairs", len(dates), "sessions")


if __name__ == "__main__":
    main()
