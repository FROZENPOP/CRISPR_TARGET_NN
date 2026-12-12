"""Build the cleaned training set from the raw filtered dataset.

Run: python prepare_data.py
In:  FINAL_FILTERED_CRISPR_DATA.csv
Out: FINAL_FILTERED_CRISPR_DATA_CLEANED.csv

Two things this script exists to get right.

1. The target. `score_drug_gene_rank` is the experimental screen outcome:
   knockout efficiency, rank-transformed within each gene/drug screen. It is
   Azimuth's own regression target (azimuth/load_data.py returns it in the
   label tuple, not the feature set), so it must be predicted, never fed in.
   `score_drug_gene_threshold` is the same label at a 0.8 cutoff and is
   dropped for the same reason.

2. The baselines. All three of the raw file's prediction columns are Azimuth
   *outputs*, not measurements, and they are stored as string reprs of
   1-element numpy arrays ("[0.50806356]") that pd.to_numeric silently turns
   into NaN. They are parsed here and renamed so nothing can mistake one of
   them for a label. The raw file is Azimuth's own
   azimuth/data/FC_plus_RES_withPredictions.csv (all 5,310 rows match to
   within 5e-10) with two extra prediction columns appended.
"""

import re
import sys

import pandas as pd

RAW = "FINAL_FILTERED_CRISPR_DATA.csv"
OUT = "FINAL_FILTERED_CRISPR_DATA_CLEANED.csv"

# What the model may see, and what it has to predict.
INPUTS = ["Percent Peptide", "Amino Acid Cut position"]
TARGET = "score_drug_gene_rank"

# Azimuth's scores for the same guides, kept only to benchmark against.
# `predictions` ships with Azimuth's dataset (written by its own
# model_comparison.write_results); the other two were produced by re-running
# Azimuth, with and without the position features.
AZIMUTH = {"predictions": "azimuth_prediction",
           "model_predictions": "azimuth_prediction_rerun",
           "predictions(30mer)": "azimuth_prediction_seq_only"}

_BRACKETED = re.compile(r"^\[\s*([-+0-9.eE]+)\s*\]$")


def parse_array_repr(series):
    """Numbers stored as "[0.5]" or plain "0.5" -> float, anything else NaN."""
    text = series.astype("string").str.strip()
    inner = text.str.extract(_BRACKETED, expand=False)
    return pd.to_numeric(inner.fillna(text), errors="coerce")


def clean(raw):
    df = raw.copy()
    for src, dest in AZIMUTH.items():
        df[dest] = parse_array_repr(df[src])
    for col in INPUTS + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # A usable row needs a 30-nucleotide ACGT guide, every model input, and a
    # label. Azimuth may be missing; it is only used for comparison.
    guide = df["30mer"].astype("string").str.upper()
    valid = (
        guide.str.fullmatch("[ACGT]{30}").fillna(False)
        & df[INPUTS + [TARGET]].notna().all(axis=1)
    )
    dropped = (~valid).sum()
    df = df.loc[valid].assign(**{"30mer": guide[valid]})

    # One row per guide. MED12's 924 guides were screened under two drugs
    # (Azimuth's own loader notes MED12 is the only gene with two), and one
    # CD43 guide is repeated eight times, so 931 rows are duplicates. A
    # sequence-only model cannot tell drug conditions apart, so those labels
    # are averaged. Azimuth's score is already per-guide: it is identical in
    # every duplicate row, so averaging leaves it untouched. Keep
    # first-appearance order so the file is byte-identical on every run.
    order = df["30mer"].drop_duplicates()
    cols = INPUTS + [TARGET] + list(AZIMUTH.values())
    out = (
        df.groupby("30mer", sort=False)[cols]
        .mean()
        .reindex(order)
        .reset_index()
    )
    return out, dropped


def main():
    raw = pd.read_csv(RAW, engine="python", dtype=str)
    out, dropped = clean(raw)
    out.to_csv(OUT, index=False)

    print(f"raw rows:      {len(raw)}")
    print(f"dropped rows:  {dropped} (bad guide, missing input or missing label)")
    print(f"guides merged: {len(raw) - dropped - len(out)} duplicate rows averaged")
    print(f"clean rows:    {len(out)}")
    print(f"label range:   {out[TARGET].min():.4f} to {out[TARGET].max():.4f}")
    for col in AZIMUTH.values():
        az = out[col]
        mse = ((az - out[TARGET]) ** 2).mean()
        print(f"{col:30} present {az.notna().sum()}/{len(out)}  MSE vs label {mse:.6f}")


def demo():
    """Self-check: the parser, the averaging, and the Azimuth columns."""
    assert parse_array_repr(pd.Series(["[0.5]", "0.25", "[ 1e-2 ]", "junk", None]))\
        .round(4).tolist()[:3] == [0.5, 0.25, 0.01]
    assert parse_array_repr(pd.Series(["junk"])).isna().all()

    raw = pd.DataFrame({
        "30mer": ["A" * 30, "A" * 30, "C" * 30, "TT", "G" * 30],
        "Percent Peptide": ["10", "20", "30", "40", "50"],
        "Amino Acid Cut position": ["1", "3", "5", "7", "9"],
        "score_drug_gene_rank": ["0.1", "0.3", "0.5", "0.7", None],
        "predictions": ["0.4", "0.4", "0.8", "0.2", "0.1"],
        "model_predictions": ["[0.45]", "[0.55]", "[0.85]", "[0.1]", "[0.9]"],
        "predictions(30mer)": ["[0.4]", "[0.6]", "[0.9]", "[0.1]", "[0.9]"],
    })
    out, dropped = clean(raw)
    assert dropped == 2, dropped                       # "TT" guide, missing label
    assert out["30mer"].tolist() == ["A" * 30, "C" * 30]  # first-appearance order
    assert out.loc[0, "score_drug_gene_rank"] == 0.2    # 0.1 and 0.3 averaged
    assert out.loc[0, "azimuth_prediction"] == 0.4      # per-guide, unchanged

    raw_real = pd.read_csv(RAW, engine="python", dtype=str)
    shipped = parse_array_repr(raw_real["predictions"])
    rerun = parse_array_repr(raw_real["model_predictions"])

    # The paper's "Azimuth MSE 0.001245" is these two columns against each
    # other: one Azimuth output scored against another. Asserted here so the
    # figure stays traceable to what actually produced it.
    assert abs(((rerun - shipped) ** 2).mean() - 0.001245) < 5e-6

    # Azimuth's score is one number per guide, so duplicate rows agree
    # exactly. This is also why `predictions` cannot be a measurement: the
    # same guide was screened against two different drugs.
    dupes = raw_real["30mer"].duplicated(keep=False)
    spread = shipped[dupes].groupby(raw_real.loc[dupes, "30mer"]).agg(lambda s: s.max() - s.min())
    assert spread.max() == 0, spread.max()

    real, _ = clean(raw_real)
    assert real["azimuth_prediction"].notna().all()
    print("demo: ok")


if __name__ == "__main__":
    demo() if "--check" in sys.argv else main()
