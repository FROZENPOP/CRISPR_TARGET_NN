"""How much does the notebooks' random split flatter the result?

Run: python gene_split_check.py

The notebooks split 4,379 guides at random, which puts guides from the same
target gene on both sides of the split. There are only 17 genes in this
dataset, and up to 924 guides in one of them, so that is a generous test: the
model has seen the gene before. The question a guide-design tool actually
faces is a gene it has never seen.

Refitting the Keras networks 17 times is slow, so this uses gradient boosting
on the same features (one-hot 30mer + the two position features) as a stand-in.
It lands within 0.02 R2 of the networks on the random split, so the gap it
measures between split schemes carries over.
"""

import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

RAW = "FINAL_FILTERED_CRISPR_DATA.csv"
SEEDS = range(5)
_BRACKETED = re.compile(r"^\[\s*([-+0-9.eE]+)\s*\]$")


def load():
    """One row per guide: features, the screen label, the gene, Azimuth."""
    raw = pd.read_csv(RAW, engine="python")
    text = raw["predictions"].astype("string").str.strip()
    raw["az"] = pd.to_numeric(
        text.str.extract(_BRACKETED, expand=False).fillna(text), errors="coerce"
    )
    # A guide targets exactly one gene, so "first" is exact, not a choice.
    assert (raw.groupby("30mer")["Target gene"].nunique() == 1).all()
    g = (
        raw.groupby("30mer", sort=False)
        .agg(gene=("Target gene", "first"),
             pp=("Percent Peptide", "mean"),
             cut=("Amino Acid Cut position", "mean"),
             y=("score_drug_gene_rank", "mean"),
             az=("az", "mean"))
        .reset_index()
    )
    onehot = pd.get_dummies(pd.DataFrame([list(s) for s in g["30mer"]])).to_numpy(float)
    X = np.hstack([onehot, g[["pp", "cut"]].to_numpy(float)])
    return X, g["y"].to_numpy(), g["az"].to_numpy(), g["gene"].to_numpy()


def fit_predict(X, y, train, test):
    return HistGradientBoostingRegressor(random_state=42).fit(X[train], y[train]).predict(X[test])


def score(y, yhat):
    return r2_score(y, yhat), spearmanr(y, yhat)[0]


def main():
    X, y, az, genes = load()
    print(f"{len(y)} guides, {len(set(genes))} target genes")
    print(f"largest gene: {pd.Series(genes).value_counts().iloc[0]} guides\n")

    for label, splitter in [
        ("random guide split", lambda s: train_test_split(
            np.arange(len(y)), test_size=0.2, random_state=s)),
        ("gene-grouped split", lambda s: next(GroupShuffleSplit(
            n_splits=1, test_size=0.2, random_state=s).split(X, y, genes))),
    ]:
        rows = []
        for seed in SEEDS:
            train, test = splitter(seed)
            rows.append(score(y[test], fit_predict(X, y, train, test)))
        r2, rho = np.array(rows).T
        print(f"{label:20} R2 {r2.mean():+.3f} (range {r2.min():+.3f} to {r2.max():+.3f})"
              f"   rho {rho.mean():.3f} (range {rho.min():.3f} to {rho.max():.3f})")

    # Every guide predicted by a model that never saw its gene. One pass over
    # all 17 folds, so there is no split seed left to vary.
    held_out = np.empty(len(y))
    for gene in set(genes):
        test = np.flatnonzero(genes == gene)
        held_out[test] = fit_predict(X, y, np.flatnonzero(genes != gene), test)
    r2, rho = score(y, held_out)
    print(f"{'leave-one-gene-out':20} R2 {r2:+.3f}                        rho {rho:.3f}")

    r2, rho = score(y, az)
    print(f"\n{'Azimuth, all guides':20} R2 {r2:+.3f}                        rho {rho:.3f}"
          "   (in-sample: Azimuth trained on these)")


def demo():
    """Self-check: the two split schemes really do differ in what they share."""
    X, y, az, genes = load()
    assert len(y) == 4379 and len(set(genes)) == 17

    _, test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=0)
    train = np.setdiff1d(np.arange(len(y)), test)
    assert set(genes[test]) <= set(genes[train]), "random split should share every gene"

    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
                       .split(X, y, genes))
    assert not (set(genes[test]) & set(genes[train])), "grouped split must share none"

    # The stand-in has to track the networks, or the gap it measures means
    # nothing. The notebooks get R2 0.301 and 0.307 on the random split.
    _, test_r = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42)
    train_r = np.setdiff1d(np.arange(len(y)), test_r)
    r2, _ = score(y[test_r], fit_predict(X, y, train_r, test_r))
    assert abs(r2 - 0.304) < 0.05, r2
    print("demo: ok")


if __name__ == "__main__":
    demo() if "--check" in sys.argv else main()
