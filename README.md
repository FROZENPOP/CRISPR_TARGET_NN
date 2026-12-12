# CRISPR gRNA On-Target Efficiency Prediction

Deep-learning models that predict how efficiently a CRISPR-Cas9 guide RNA will cut at its intended
target, trained on pooled-screen knockout data and benchmarked against **Azimuth**, the established
model-based approach.

This repository holds the code, data, and supplementary material for:

> **Investigating the Efficiency of Model-Based Approaches in Designing Guide RNAs for CRISPR**
> Shreyas Sindhaval

---

## Why this exists

In CRISPR-Cas9 editing, the guide RNA (gRNA) determines *where* Cas9 cuts. A good gRNA maximizes
**on-target activity** while minimizing **off-target** cleavage, so guide choice largely decides
whether an edit succeeds. Testing candidate guides in the lab is slow and expensive, which is why
predictive models are used to rank guides before anyone touches a bench.

This study asks a direct question: how reliable are those models, and can a small neural network
trained only on the guide sequence and where it cuts get close to one? Two two-branch networks are
trained on knockout-efficiency measurements from Doench et al.'s pooled screens and scored against
Azimuth on the same held-out guides. Neither beats it, but both land within reach of it on sequence
information alone.

---

## A correction to the earlier version of this work

**The numbers in the paper draft and in the first two versions of this README are not what they
claim to be, and the headline comparison in them is circular.** Anyone reading those should start
here.

The raw file is Azimuth's own `azimuth/data/FC_plus_RES_withPredictions.csv` — all 5,310 rows and
every shared column match it to within 5e-10 — with two more prediction columns appended. Two of its
columns were being used for the wrong jobs:

- **`predictions` was used as the training target.** It is not a measurement. It is Azimuth's model
  output, written by Azimuth's own `model_comparison.write_results`. Training on it means the
  networks were learning to imitate Azimuth from the same inputs Azimuth uses, not to predict
  editing efficiency. Two further signs: across the 924 MED12 guides the file screens under two
  drugs, `predictions` is byte-identical in both rows while the measured outcome differs, which no
  real measurement under two conditions would do; and `prepare_data.py --check` asserts it.
- **`score_drug_gene_rank` was used as a fourth model input.** It is the experimental outcome —
  knockout efficiency, rank-transformed within each gene/drug screen — and it is Azimuth's own
  regression target, returned in the label tuple by `azimuth/load_data.py`, not in its feature set.
  Feeding it to the model hands over the answer. (`score_drug_gene_threshold` is the same label at a
  0.8 cutoff, and is dropped for the same reason.)

So the paper's reported baseline, "Azimuth MSE 0.001245", is one Azimuth output scored against
another. It is reproduced exactly, as 0.0012446, in `prepare_data.py --check`, where it is labelled
as what it is.

**What this version does instead.** `score_drug_gene_rank` is the training target. The inputs are the
30mer plus the two position features, which is everything you know about a guide before you run the
experiment. Azimuth's score is the baseline. The numbers below are much lower than the old ones and
they measure the thing the title claims to measure.

---

## Results

Both networks and Azimuth scored on the **same 876 held-out guides**, against the measured screen
label. Lower MSE is better; Spearman ρ is the number that matters for guide selection, which is a
ranking job.

| Model | Sequence branch | MSE | MAE | R² | Pearson r | Spearman ρ |
|---|---|---|---|---|---|---|
| `crispr-rnn` | CNN + GRU | 0.0590 | 0.194 | 0.307 | 0.561 | 0.556 |
| `crispr-keras` | CNN only | 0.0595 | 0.193 | 0.301 | 0.569 | 0.565 |
| **Azimuth** | n/a | **0.0471** | **0.179** | **0.447** | **0.697** | **0.700** |

**Takeaways**

- **Azimuth is still ahead, and its margin is a ceiling rather than a fair one.** Azimuth was
  trained on these guides, so 0.447 is an in-sample figure for it and a held-out figure for the
  networks. The real gap is smaller than the table shows, and nothing here establishes how much.
- **A sequence-only network gets most of the way there.** ρ 0.56 against 0.70 from a purpose-built
  model that also used off-target scoring and a much larger training set. That range is consistent
  with what Doench et al. report for on-target prediction, which is the main sign that this setup is
  now measuring editing efficiency rather than imitating a scorer.
- **The GRU buys nothing.** CNN + GRU and CNN-only land within 0.006 R² of each other, so the
  recurrent layer is not earning its keep at this data size. Added capacity is not the missing
  ingredient.
- **In-sample numbers look better and mean little.** Retrained on all 4,379 guides, the networks
  reach MSE 0.0503 (CNN + GRU) and 0.0385 (CNN-only) on rows they trained on. That is a fit-quality
  check, not a generalization estimate.

> **Reproducing these numbers.** One run of each notebook at seed 42 on the cleaned dataset
> (TensorFlow 2.22, CPU). Expect small movement between runs and machines; the ordering is stable.
> `gene_split_check.py` measures the seed-to-seed spread with a cheaper model: R² 0.287 to 0.332
> across five random splits.

---

## Limitations

**The dataset has 17 target genes.** 4,379 guides sounds like a lot, but they come from 17 genes,
and one of them (MED12) contributes 924 of them. The notebooks split guides at random, which puts
guides from the same gene on both sides. A guide-design tool faces genes it has never seen, so that
split is generous. `gene_split_check.py` quantifies it, using gradient boosting on the same features
as a stand-in because refitting the networks 17 times is slow:

```
random guide split   R2 +0.310 (range +0.287 to +0.332)   rho 0.549 (range 0.518 to 0.575)
gene-grouped split   R2 +0.210 (range +0.139 to +0.250)   rho 0.465 (range 0.422 to 0.498)
leave-one-gene-out   R2 +0.209                            rho 0.459
```

Holding out whole genes costs about a third of the R². A single gene-grouped split is too noisy to
quote — 4 held-out genes, and R² ranges from 0.139 to 0.250 across five seeds — which is why
leave-one-gene-out over all 17 folds is the figure to use. **Treat ρ ≈ 0.46, not 0.56, as the
estimate for a new gene.** Extending this work should report gene-held-out cross-validation, as
Doench et al. do.

**Other things a reader should know.**

- Every number here is a single seed. The spread above is measured with the stand-in model, not the
  networks themselves.
- The label is rank-transformed *within* each gene/drug screen, so it is only comparable inside a
  screen. It is not an absolute editing rate, and the model cannot predict one.
- Each gene was screened under one of four conditions (`nodrug`, `PLX_2uM`, `AZD_200nM`,
  `6TG_2ug/mL`), except MED12, whose 924 guides were screened under two. A sequence-only model
  cannot tell those apart, so those labels are averaged, which discards whatever is drug-specific.
- The flow-cytometry half of the data combines human and mouse screens, which Azimuth merges in
  `combine_organisms`. Nothing here models the difference.
- One CD43 guide appears eight times, carrying two different `Percent Peptide` annotations
  (33.67 and 35.95) for the same sequence. Averaging blends them.
- Azimuth's comparison numbers are in-sample throughout. A clean comparison needs guides Azimuth was
  not trained on.
- `Percent Peptide` is 101.0 on four rows, which is out of range for a percentage. They are kept as
  they are.

---

## Repository contents

| File | What it is |
|---|---|
| `crispr-rnn.ipynb` | CNN + GRU hybrid model. |
| `crispr-keras.ipynb` | CNN-only variant, kept for the ablation comparison. |
| `prepare_data.py` | Builds the cleaned dataset from the raw file. `--check` runs its self-test. |
| `gene_split_check.py` | Measures how much the random split flatters the result. `--check` self-tests. |
| `FINAL_FILTERED_CRISPR_DATA.csv` | Raw data: 5,310 rows, Azimuth's own dataset file. |
| `FINAL_FILTERED_CRISPR_DATA_CLEANED.csv` | What the notebooks read: 4,379 guides, one row each. |
| `SupplementaryTable1.xlsx` | Full supplementary table, same schema, unfiltered. |

### Preparing the data

MED12's 924 guides were screened under two drugs, and one CD43 guide is repeated eight times, so
`prepare_data.py` averages the numeric columns per `30mer` (931 duplicate rows merged, 4,379 guides
left), parses all three Azimuth columns out of
the `[0.5]` string reprs the export stores them as, and keeps only guides that are 30 ACGT
nucleotides with every input present. No row is dropped for that reason in the current data.

```
python prepare_data.py           # rebuild FINAL_FILTERED_CRISPR_DATA_CLEANED.csv
python prepare_data.py --check   # self-test, including the circular 0.001245 figure
python gene_split_check.py       # random vs gene-grouped vs leave-one-gene-out
```

### Dataset columns

Assembled by Azimuth from **Doench et al.**'s pooled screens: the flow-cytometry screens (`nodrug`)
and the drug-resistance screens, which Azimuth loads as its V1 and V2 data. Azimuth's own predictions
ship alongside the measurements in the same file, which is how they came to be mistaken for labels.
Earlier versions of this README credited DepMap and GeCKOv1 as sources; nothing in the file or in
Azimuth's loader supports that.

| Column | Role |
|---|---|
| `30mer` | Guide sequence, model input |
| `Percent Peptide` | How far along the protein the cut falls, model input |
| `Amino Acid Cut position` | Amino acid position of the cut, model input |
| `score_drug_gene_rank` | **Training target**: measured knockout efficiency, ranked within screen |
| `score_drug_gene_threshold` | The same label at a 0.8 cutoff. Dropped — it is the answer |
| `predictions` | **Azimuth's own output**, shipped with its dataset. `azimuth_prediction` in the cleaned file, and the baseline |
| `model_predictions` | Azimuth re-run with position features. `azimuth_prediction_rerun`. The paper's "baseline" |
| `predictions(30mer)` | Azimuth re-run on sequence alone. `azimuth_prediction_seq_only` |
| `Target gene`, `drug` | Metadata, not fed to the model. `Target gene` is what `gene_split_check.py` groups on |

The `30mer` consists of 4 nucleotides upstream, the 23-nucleotide protospacer with a canonical
**NGG** PAM, and 3 nucleotides downstream.

---

## Model architecture

Both models are two-branch Keras functional models. The branches differ in a single layer, which is
precisely what the ablation tests.

**Sequence branch.** Nucleotides are tokenized at character level and embedded rather than one-hot
encoded, which avoids the high dimensionality that hurts generalization:

```
30mer -> Embedding(5 -> 16) -> Conv1D(64, k=3, relu) -> MaxPool(2)
                            -> Conv1D(128, k=3, relu) -> MaxPool(2)
                            -> Flatten        # crispr-keras
                            -> GRU(64)        # crispr-rnn
```

The convolutions pick up local motifs, effectively learned k-mers, while pooling cuts
dimensionality and the GRU captures dependencies spanning the whole 30mer.

**Numeric branch.** The two position features, with batch normalization and dropout guarding against
overfitting:

```
[Percent Peptide, Amino Acid Cut position]
  -> BatchNorm -> Dense(256, relu) -> BatchNorm -> Dropout(0.3)
               -> Dense(256, relu) -> BatchNorm -> Dropout(0.3)
               -> Dense(128, relu)
```

**Head.** `Concatenate -> Dense(64, relu) -> Dense(1, sigmoid)`. The sigmoid bounds predictions to
[0, 1], which is the range of the rank label.

**Training.** Adam, MSE loss, up to 28 epochs (early stopping with patience=7), batch size 32, and a
70/15/15 split (`random_state=42`). `StandardScaler` is fit on the training split only, and the
character tokenizer is fit on the sequences. Learning rate is halved when validation loss plateaus
(`ReduceLROnPlateau`).

---

## Usage

The notebooks read `FINAL_FILTERED_CRISPR_DATA_CLEANED.csv` from the repository root, so they run
locally with no path edits. Install the dependencies with:

```bash
pip install -r requirements.txt
```

No trained weights are checked in, so run `crispr-rnn.ipynb` from top to bottom first. That leaves
`model` and `scaler` (70/15/15 split), `model_all` and `scaler_all` (all rows), and `tokenizer` in
scope, after which you can score a new guide:

```python
prediction = predict_efficiency(
    sequence="CAGAAAAAAAAACACTGCAACAAGAGGGTA",
    percent_peptide=72.87,
    amino_acid_cut=360,
)
print(f"Predicted Efficiency: {prediction:.4f}")
```

Every argument is something you know before the experiment. The score is on the screen's rank scale,
so it is useful for ranking candidate guides against each other, not as an absolute editing rate. The
sequence must be exactly 30 nucleotides in the layout described above, or the score is meaningless,
because the model learned position-specific motifs.

---

## Improvements over the original

1. **A target that is a measurement.** The networks train on `score_drug_gene_rank`, the screen
   outcome, instead of on Azimuth's own output. This is the change that makes the rest meaningful.

2. **No leaked label.** `score_drug_gene_rank` is predicted rather than fed in, and
   `score_drug_gene_threshold` — the same label binarized — stays out of the model.

3. **A real baseline, on real rows.** All three of the raw file's Azimuth columns are parsed out of
   their `[0.5]` string form, so the baseline covers every guide instead of 21% of them, and model
   and baseline are scored on exactly the same held-out rows. Each column is named for what it is.

4. **The gene-level limit is measured, not assumed.** `gene_split_check.py` reports what holding out
   whole genes costs, so the headline number comes with the caveat attached.

5. **A usable prediction function.** `predict_efficiency` no longer asks the caller for the screen
   outcome, so it can actually score a guide that has not been tested.

6. **Honest provenance.** `NOTICE` records that the data file is Azimuth's own, and carries the
   BSD-3-Clause notice that redistributing it requires.

7. **Spearman reported.** Guide selection is a ranking problem, so rank correlation is reported
   alongside MSE, R² and Pearson r.

8. **Output constraint** — the output layer uses sigmoid activation to bound predictions to [0, 1].

9. **Early stopping** (patience=7) and **learning rate scheduling** (`ReduceLROnPlateau`).

10. **Validation split** — 70/15/15 instead of 80/20, giving a validation set for monitoring.

11. **Duplicate handling** — guides screened more than once are averaged.

12. **Reproducibility** — seeds set for numpy and TensorFlow; `prepare_data.py` rebuilds the cleaned
    CSV in a fixed row order with a self-test.

13. **Cleaner code** — unused `torch` import removed, `scipy` added to `requirements.txt` (it was
    imported but never declared), the architecture defined once in `build_model()` so the held-out
    and production models cannot drift apart, and the production retrain holds back its own
    validation slice so the callbacks it passes actually fire.

---

## Conclusion

Conventional machine learning for on-target specificity is reliable, and on this dataset it stays
ahead: Azimuth reaches ρ 0.70 against the measured screen label where the networks reach 0.56. The
answer to the question this study asks is no — a small two-branch network does not beat a
purpose-built model.

What it does show is that most of Azimuth's signal is recoverable from the 30mer and the cut position
alone, by a model with no off-target scoring and a fraction of the training data. That is the result
worth reporting, and it is a smaller claim than the one the paper draft makes.

Two caveats for anyone extending this work, beyond those in
[Limitations](#limitations). The GRU earns nothing over the CNN-only variant at this data size.
And adding parameters such as GC content or cell type will need considerably more training data —
and more than 17 genes — before the model stays reliable.

---

## Citation

If you use these models, please cite:

> Sindhaval, S. *Investigating the Efficiency of Model-Based Approaches in Designing Guide RNAs for
> CRISPR.*

The paper draft predates the correction described above and should not be cited for its reported
figures.

---

## License

The code in this repository is released under the [MIT License](LICENSE).

The data files are **not** covered by it. `FINAL_FILTERED_CRISPR_DATA.csv` is Azimuth's own dataset
file, redistributed under the BSD 3-Clause License of Microsoft Research, and it derives in turn from
Doench et al.'s screen data. See [NOTICE](NOTICE) for the required notice and the sources to cite.

---

## References

- Doench, J. G. et al. "Optimized sgRNA design to maximize activity and minimize off-target effects
  for genetic screens with CRISPR-Cas9." *Nature Biotechnology* 34(2), 2016.
  https://doi.org/10.1038/nbt.3437
- Doench, J. G. et al. "Rational design of highly active sgRNAs for CRISPR-Cas9-mediated gene
  inactivation." *Nature Biotechnology* 32(12), 2014. https://doi.org/10.1038/nbt.3026
- Konstantakos, V. et al. "CRISPR-Cas9 gRNA efficiency prediction: an overview of predictive tools
  and the role of deep learning." *Nucleic Acids Research* 50(7), 3616-3637, 2022.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC9023298
- Azimuth, Microsoft Research. The source of the dataset file and of the baseline scores.
  https://github.com/MicrosoftResearch/Azimuth
