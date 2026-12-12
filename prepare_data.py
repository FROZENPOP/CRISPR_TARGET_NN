"""Build the cleaned training set from the raw filtered dataset.

Run: python prepare_data.py
In:  FINAL_FILTERED_CRISPR_DATA.csv
Out: FINAL_FILTERED_CRISPR_DATA_CLEANED.csv

Why this script exists: the Azimuth baseline columns in the raw file are stored
as string reprs of 1-element numpy arrays ("[0.50806356]"), so pd.to_numeric
turns them into NaN. Parsing them by hand is the only way to keep the baseline,
and `model_predictions` is the column the paper benchmarks against.
"""

import re
import sys

import pandas as pd

RAW = "FINAL_FILTERED_CRISPR_DATA.csv"
OUT = "FINAL_FILTERED_CRISPR_DATA_CLEANED.csv"

# Model inputs, the target, and the two Azimuth outputs kept for comparison.
INPUTS = ["Percent Peptide", "Amino Acid Cut position", "score_drug_gene_rank"]
TARGET = "predictions"
# `model_predictions` is the Azimuth baseline reported in the paper (Rule Set 2
# scoring of the same guides). `predictions(30mer)` is a weaker sequence-only
# Azimuth output; it is kept, under a name that says so, but is not the baseline.
AZIMUTH = {"model_predictions": "azimuth_prediction",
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
    # target. Azimuth may be missing; it is only used for comparison.
    guide = df["30mer"].astype("string").str.upper()
    valid = (
        guide.str.fullmatch("[ACGT]{30}").fillna(False)
        & df[INPUTS + [TARGET]].notna().all(axis=1)
    )
    dropped = (~valid).sum()
    df = df.loc[valid].assign(**{"30mer": guide[valid]})

    # One row per guide: the raw file repeats guides across drugs and screens,
    # so average the numeric columns. Keep first-appearance order so the file
    # is byte-identical on every run.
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

    az = out["azimuth_prediction"]
    print(f"raw rows:      {len(raw)}")
    print(f"dropped rows:  {dropped} (bad guide, missing input or missing target)")
    print(f"guides merged: {len(raw) - dropped - len(out)} duplicate rows averaged")
    print(f"clean rows:    {len(out)}")
    print(f"azimuth baseline present: {az.notna().sum()} / {len(out)}")
    print(f"target range:  {out[TARGET].min():.4f} to {out[TARGET].max():.4f}")
    mse = ((az - out[TARGET]) ** 2).mean()
    print(f"azimuth MSE vs target (all rows): {mse:.6f}")


def demo():
    """Self-check: the parser, the averaging, and the Azimuth baseline."""
    assert parse_array_repr(pd.Series(["[0.5]", "0.25", "[ 1e-2 ]", "junk", None]))\
        .round(4).tolist()[:3] == [0.5, 0.25, 0.01]
    assert parse_array_repr(pd.Series(["junk"])).isna().all()

    raw = pd.DataFrame({
        "30mer": ["A" * 30, "A" * 30, "C" * 30, "TT", "G" * 30],
        "Percent Peptide": ["10", "20", "30", "40", "50"],
        "Amino Acid Cut position": ["1", "3", "5", "7", "9"],
        "score_drug_gene_rank": ["0.1", "0.3", "0.5", "0.7", "0.9"],
        "predictions": ["0.4", "0.6", "0.8", "0.2", None],
        "model_predictions": ["[0.45]", "[0.55]", "[0.85]", "[0.1]", "[0.9]"],
        "predictions(30mer)": ["[0.4]", "[0.6]", "[0.9]", "[0.1]", "[0.9]"],
    })
    out, dropped = clean(raw)
    assert dropped == 2, dropped                       # "TT" guide, missing target
    assert out["30mer"].tolist() == ["A" * 30, "C" * 30]  # first-appearance order
    assert out.loc[0, "predictions"] == 0.5            # 0.4 and 0.6 averaged
    assert out.loc[0, "azimuth_prediction"] == 0.5     # parsed, then averaged

    # The real file: parsing the baseline back must reproduce the paper's
    # 0.001245 on the raw rows, and survive deduplication.
    raw_real = pd.read_csv(RAW, engine="python", dtype=str)
    az_raw = parse_array_repr(raw_real["model_predictions"])
    target_raw = pd.to_numeric(raw_real["predictions"], errors="coerce")
    assert abs(((az_raw - target_raw) ** 2).mean() - 0.001245) < 5e-6

    real, _ = clean(raw_real)
    az = real["azimuth_prediction"]
    assert az.notna().mean() > 0.99, az.notna().mean()
    mse = ((az - real["predictions"]) ** 2).mean()
    assert abs(mse - 0.001245) < 2e-5, mse   # 0.0012555 after averaging guides
    print("demo: ok")


if __name__ == "__main__":
    demo() if "--check" in sys.argv else main()
