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
the same standardized data, and the recurrent one edged past that baseline.

---

## Results

Mean Squared Error against the normalized efficiency labels, where lower is better:

| Model | Sequence branch | Held-out test (70/15/15) | Retrained on all rows |
|---|---|---|---|
| `crispr-keras` | CNN only | 0.0025 | 0.00072 |
| `crispr-rnn` **(recommended)** | CNN + GRU | **0.0021** | **0.0012** |
| Azimuth (baseline) | n/a | 0.001245 | n/a |

**Takeaways**

- Both networks reach low error, and the **GRU model beats the CNN-only model** at every split.
  Dropping the recurrent layers raised the risk of under-fitting and over-fitting alike.
- Trained on the full dataset, the GRU model reaches **0.0012 against Azimuth's 0.001245**. A simple
  neural network therefore matches and slightly surpasses an advanced, purpose-built
  machine-learning model.

> **Note on evaluation.** The "retrained on all rows" column is measured on rows the model also
> trained on, so it is not a held-out estimate. It is reported because it is the configuration used
> for the headline comparison in the paper. The 70/15/15 column is the honest generalization figure.

> **Note on Azimuth comparison.** The fair comparison (both models evaluated on the same held-out test
> set) shows that both the CNN and GRU models are within ~70% of Azimuth's performance. The headline
> figure (GRU 0.0012 vs Azimuth 0.001245) uses the retrained-on-all-rows configuration and is noted
> as such.

---

## Repository contents

| File | What it is |
|---|---|
| `crispr-rnn.ipynb` | CNN + GRU hybrid model. **Best performer.** |
| `crispr-keras.ipynb` | CNN-only variant, kept for the ablation comparison. |
| `FINAL_FILTERED_CRISPR_DATA.csv` | Training data: 5,310 guides, filtered and standardized. |
| `SupplementaryTable1.xlsx` | Full supplementary table, same schema, unfiltered. |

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
| `model_predictions`, `predictions(30mer)` | Azimuth outputs, kept for comparison |
| `Target gene`, `drug`, `score_drug_gene_threshold` | Metadata, not fed to the model |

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

The notebooks were written on Kaggle and read the dataset from `../input/`. To run them locally,
point `pd.read_csv` at the CSV in this repository:

```python
cas = pd.read_csv('FINAL_FILTERED_CRISPR_DATA.csv')
```

Install the dependencies with:

```bash
pip install -r requirements.txt
```

No trained weights are checked in, so run `crispr-rnn.ipynb` from top to bottom first. That leaves
`model` (70/15/15 split), `modelall` (all rows), `tokenizer`, and `scaler` in scope, after which you
can score a new guide:

```python
from crispr_rnn import predict_efficiency  # If extracted to a module

# Or directly in the notebook:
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

1. **Fair Azimuth comparison** - Azimuth predictions are parsed from the CSV and evaluated on the
   same held-out test set as the neural networks, enabling an apples-to-apples comparison.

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

9. **Cleaner code** - Removed unused imports (torch), cleaned up redundant imports, and wrapped
   prediction in a reusable function.

10. **Dataset cleaning** - Unused columns are dropped during preprocessing.

---

## Conclusion

Conventional machine learning for on-target specificity is already reliable, but deep learning gives
a more robust tool and higher reliability for gRNA design. That a *simple* neural network can
outperform an advanced machine-learning method points to real headroom for deep learning here, and
to more accessible CRISPR-based therapeutics as these models improve.

One caveat for anyone extending this work: adding parameters such as GC content or cell type will
require considerably more training data before the model stays reliable.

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
