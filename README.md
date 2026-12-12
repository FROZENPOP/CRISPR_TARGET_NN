# CRISPR gRNA On-Target Efficiency Prediction

Deep-learning models that predict how efficiently a CRISPR-Cas9 guide RNA will cut at its intended
target, benchmarked against **Azimuth**, the established model-based approach.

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
beat them? Azimuth, which combines Rule Set 2 on-target scoring with CFD off-target scoring, was
scored against Doench et al. knockout-efficiency data and reached an **MSE of 0.001245**, confirming
that conventional machine learning is already dependable. Two neural networks were then trained on
the same standardized data. Neither beats that baseline on held-out guides.

---

## Results

All three scored on the **same 876 held-out guides**, against the normalized efficiency labels.
Lower MSE is better.

| Model | Sequence branch | MSE | MAE | R² | Pearson r |
|---|---|---|---|---|---|
| `crispr-keras` | CNN only | 0.00239 | 0.0379 | 0.888 | 0.943 |
| `crispr-rnn` | CNN + GRU | 0.00239 | 0.0384 | 0.888 | 0.943 |
| **Azimuth (baseline)** | n/a | **0.00132** | **0.0278** | **0.938** | **0.969** |

**Takeaways**

- **Azimuth wins.** On held-out guides its MSE is roughly 45% lower than either network's, and both
  networks sit about 81% above it. The answer to the question this study asks is no: a small neural
  network on these features does not beat a purpose-built model.
- **The GRU buys nothing here.** The recurrent and CNN-only variants land on the same error (0.00239
  both), so the extra layer is not earning its keep on this dataset.
- **In-sample numbers look much better and mean little.** Retrained on all 4,379 rows, the networks
  reach 0.00124 (GRU) and 0.00115 (CNN-only) on the rows they trained on. That is the configuration
  behind the headline figure in the paper, and it is not a generalization estimate.

> **Reproducing these numbers.** One run of each notebook at seed 42 on the cleaned dataset
> (TensorFlow 2.22, CPU). Expect small movement between runs and machines; the ordering is stable.

> **About the Azimuth column.** The raw export stores Azimuth's output as text like `[0.50806356]`,
> which silently becomes `NaN` if read with `pd.to_numeric`. `prepare_data.py` parses it properly, so
> the baseline covers all 4,379 guides. The paper's baseline is `model_predictions`; the raw file's
> other Azimuth column, `predictions(30mer)`, is a weaker sequence-only output (MSE 0.0055) and is
> carried through as `azimuth_prediction_seq_only`. Comparing against that one instead flatters the
> networks and should not be used as the baseline.

---

## Repository contents

| File | What it is |
|---|---|
| `crispr-rnn.ipynb` | CNN + GRU hybrid model. |
| `crispr-keras.ipynb` | CNN-only variant, kept for the ablation comparison. |
| `prepare_data.py` | Builds the cleaned dataset from the raw file. `--check` runs its self-test. |
| `FINAL_FILTERED_CRISPR_DATA.csv` | Raw training data: 5,310 rows, filtered and standardized. |
| `FINAL_FILTERED_CRISPR_DATA_CLEANED.csv` | What the notebooks read: 4,379 guides, one row each. |
| `SupplementaryTable1.xlsx` | Full supplementary table, same schema, unfiltered. |

### Preparing the data

The raw file repeats guides across drugs and screens, so `prepare_data.py` averages the numeric
columns per `30mer` (931 duplicate rows merged, 4,379 guides left), parses both Azimuth columns out
of their `[0.5]` string form, and keeps only guides that are 30 ACGT nucleotides with every input
present. No row is dropped for that reason in the current data. Three labels are very slightly
negative (minimum -0.0162) and are kept as they are.

```
python prepare_data.py          # rebuild FINAL_FILTERED_CRISPR_DATA_CLEANED.csv
python prepare_data.py --check  # self-test, including the 0.001245 Azimuth figure
```

### Dataset columns

Assembled and standardized from **DepMap**, **GeCKOv1**, and **Doench et al.** knockout-efficiency
data so that predictions from different sources could be compared on one scale.

| Column | Role |
|---|---|
| `30mer` | Guide sequence, model input |
| `Percent Peptide` | Model input |
| `Amino Acid Cut position` | Model input |
| `score_drug_gene_rank` | Model input |
| `predictions` | **Training target**, the normalized on-target efficiency |
| `model_predictions` | **Azimuth baseline**, Rule Set 2 scoring. `azimuth_prediction` in the cleaned file |
| `predictions(30mer)` | Weaker sequence-only Azimuth output. `azimuth_prediction_seq_only` in the cleaned file |
| `Target gene`, `drug`, `score_drug_gene_threshold` | Metadata, not fed to the model, dropped when cleaning |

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

**Numeric branch.** Three tabular features, with batch normalization and dropout guarding against
overfitting:

```
[Percent Peptide, Amino Acid Cut position, score_drug_gene_rank]
  -> BatchNorm -> Dense(256, relu) -> BatchNorm -> Dropout(0.3)
               -> Dense(256, relu) -> BatchNorm -> Dropout(0.3)
               -> Dense(128, relu)
```

**Head.** `Concatenate -> Dense(64, relu) -> Dense(1, sigmoid)`, giving an efficiency score in the
0 to 1 range. The sigmoid activation constrains predictions to [0, 1], which is biologically
meaningful for efficiency scores.

**Training.** Adam, MSE loss, up to 28 epochs (early stopping with patience=7), batch size 32, and a
70/15/15 split (`random_state=42`). The epoch count was chosen from the loss curves and dataset size.
`StandardScaler` is fit on the training split only, and the character tokenizer is fit on the sequences.
Learning rate is halved when validation loss plateaus (`ReduceLROnPlateau`).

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
    score_rank=0.083682008
)
print(f"Predicted Efficiency: {prediction:.4f}")
```

The sequence must be exactly 30 nucleotides in the layout described above, or the score is
meaningless, because the model learned position-specific motifs.

---

## Improvements over original

This version includes the following fixes and improvements:

1. **Fair Azimuth comparison** - Azimuth's scores are parsed out of their `[0.5]` string form, so
   the baseline covers every guide instead of 21% of them, and both the model and the baseline are
   scored on exactly the same held-out rows. On that footing Azimuth is ahead, which reverses the
   earlier claim that the networks beat it.

2. **Output constraint** - The output layer now uses sigmoid activation to constrain predictions
   to [0, 1], which is biologically meaningful for efficiency scores.

3. **Early stopping** - Training stops when validation loss plateaus (patience=7), preventing
   overfitting and saving compute.

4. **Learning rate scheduling** - `ReduceLROnPlateau` halves the learning rate when progress stalls,
   enabling finer convergence.

5. **Validation split** - Data is split 70/15/15 (train/val/test) instead of 80/20, providing a
   validation set for monitoring during training.

6. **Duplicate handling** - Duplicate sequences are averaged to reduce noise from biological replicates.

7. **Additional metrics** - MAE, R², and Pearson correlation are reported alongside MSE.

8. **Reproducibility** - Random seeds are set for numpy and TensorFlow.

9. **Cleaner code** - Removed unused imports (torch), defined the architecture once in
   `build_model()` so the held-out and production models cannot drift apart, and wrapped prediction
   in a reusable function that validates its input.

10. **Reproducible dataset** - `prepare_data.py` builds the cleaned CSV from the raw file, in a
    fixed row order, with a self-test.

11. **Working callbacks on the production run** - the retrain-on-all-rows fit now holds back a
    validation slice, so the early stopping and learning-rate callbacks it passes actually fire.
    It also uses its own scaler, leaving the held-out evaluation reproducible.

---

## Conclusion

Conventional machine learning for on-target specificity is already reliable, and on this dataset it
stays ahead: Azimuth's MSE on held-out guides is about 45% lower than either network's. A two-branch
network trained on a 30mer plus three tabular features gets within striking distance of a
purpose-built model, which is worth knowing, but it does not replace it.

The earlier version of this README reported the opposite. That comparison scored the networks on all
held-out guides while scoring Azimuth on a fifth of them, and used a weaker Azimuth column than the
paper's baseline. Both are fixed here.

Two caveats for anyone extending this work. The GRU earns nothing over the CNN-only variant at this
data size, so added capacity is not the missing ingredient. And adding parameters such as GC content
or cell type will need considerably more training data before the model stays reliable.

---

## Citation

If you use these models, please cite:

> Sindhaval, S. *Investigating the Efficiency of Model-Based Approaches in Designing Guide RNAs for
> CRISPR.*

---

## License

The code in this repository is released under the [MIT License](LICENSE).

The data files, `FINAL_FILTERED_CRISPR_DATA.csv` and `SupplementaryTable1.xlsx`, are **not** covered
by it. They derive from the supplementary data of Doench et al. (2016) together with DepMap and
GeCKOv1, each of which carries its own terms. Cite those sources directly if you reuse the data.
See [NOTICE](NOTICE) for details.

---

## References

- Doench, J. G. et al. "Optimized sgRNA design to maximize activity and minimize off-target effects
  of CRISPR-Cas9." *Nature Biotechnology* 34(2), 2016. https://doi.org/10.1038/nbt.3437
- Konstantakos, V. et al. "CRISPR-Cas9 gRNA efficiency prediction: an overview of predictive tools
  [opm-context: cut 1,103 of 9,057 characters. Showing lines 1-196. To read on, call read with offset=197 and limit=196.
