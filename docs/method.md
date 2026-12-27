# Method and settings

[← README](../README.md) · [Data](data.md) · [Reproducibility](reproducibility.md)

## MEnKF-ANN

The settings of Section 4.2 of the paper. In the code they are `menkf.PAPER`, and `new_run.py` changes any of them
from the command line ([New runs](../README.md#new-runs)).

| Setting | In the paper | Value | Option of `new_run.py` | In `menkf.PAPER` |
|---|---|---|---|---|
| Ensemble size | $`N`$ | 3000 | `--ensemble-size` | `size_ens` |
| Variance of the noise added after each update | $`\sigma^{2}_{\mathrm{fudge}}`$ | 0.02 | `--sigma2-fudge` | `fudging_var` |
| Variance of the initial network weights | $`\sigma^{2}_{\mathrm{ANNs}}`$ | 0.1 | `--sigma2-anns` | `var_weights` |
| Variance of the initial model-averaging weights | $`\sigma^{2}_{\mathrm{AvgWeights}}`$ | 0.25 | `--sigma2-avgweights` | `var_weight_weights` |
| Variance of the initial response-variance state | $`\sigma^{2}_{\mathrm{TargetVar}}`$ | 0.01 | `--sigma2-targetvar` | `var_D` |
| Batch size | $`T = 6`$ batches | 2500 rows | `--batch-size` | `batch_size` |
| Stopping rule: updates without an improvement | Section 4.2 | 6 | `--patience` | `patience` |
| Stopping rule: the smallest improvement that counts | Section 4.2 | 1 % | `--min-delta` | `min_delta` |
| Cap on the passes through the training rows | not reached by any fit | 50 | `--max-epochs` | `max_epochs` |

| Item | In the code and the paper |
|---|---|
| **Each of the four networks** | 100 inputs → 8 hidden units (linear, no activation function) → 1 output: 817 parameters |
| **Parameters per ensemble member** | $`d = 4 \times 817 + 5 = 3273`$: the four networks, four model-averaging weights and one variance state. The code stores 3276 columns; the three extra ones are never read and are kept so that a seed gives the saved numbers |
| **Batches** | $`T = 6`$: the 13,816 training rows are split at random into five batches of 2500 rows and one of 1316; each pass goes through the six batches in a new random order |
| **Stopping rule** | a reference value of the training RMSE is replaced whenever an update is at least 1 % below it; training stops after 6 successive updates (one pass) without a replacement; the update with the lowest training RMSE is reported |
| **Length of the fits** | the 20 fits ran for 11 to 20 updates; all were stopped by the rule |
| **Prediction** | mean of the predictions of the $`N`$ ensemble members |
| **95 % prediction interval** | from the 2.5th to the 97.5th percentile of the predictions of the $`N`$ ensemble members |
| **Coverage, width** | share of the test rows whose observed response lies inside their interval; mean length of the intervals |
| **RMSPE, ρ** | root mean squared prediction error on the test rows; Pearson correlation between observed and predicted test responses |
| **Seeds** | 1 to 10 for each scenario. The seed fixes the initial ensemble, the assignment of the training rows to batches, the order of the batches and the perturbations of every update |

## From the paper to the code

Where each part of the method is in [`menkf.py`](../menkf.py).

| In the paper | In the code |
|---|---|
| The four ANNs $`f^{*}_{1}, f^{*}_{2}, g^{*}_{1}, g^{*}_{2}`$ (Sections 3.1 and 4.1) | `arm` |
| Model-averaging weights $`s_t`$: softmax of $`a_t`$ (Section 3) | `softmax`, called in `forward` |
| Model-averaged prediction $`H_t X_t G_t`$, Equation (7) | `forward` |
| Initial ensemble $`U^{0} \sim \mathcal{N}(0, S_d)`$, Equation (10) | the first lines of `run` |
| Update of the ensemble, Equation (11) | `update` |
| $`\sigma^{2}_{y_t} = \log(1 + e^{\bar{b}})`$ below Equation (11) | `softplus`, called in `update` |
| Batches, stopping rule and the reported update (Section 4.2) | the loop in `run` |
| Prediction, 95 % interval, RMSPE, ρ, coverage and width (Section 4.2) | `summarize` |
| Tables 1 to 4: mean ± standard deviation over the seeds | `tables` in [`reproduce.py`](../reproduce.py) |
| Figures 1 to 6 | [`figures.py`](../figures.py) |

## The four arms

Each arm is one of the four networks and reads one 100-dimensional embedding. No dimension reduction is applied.

| Scenario | Arm 1 | Arm 2 | Arm 3 | Arm 4 |
|---|---|---|---|---|
| **1**, all omics (`all`) | DeepCDR drug | DeepCDR multi-omics: methylation, mutation and expression combined | DualGCN drug | DualGCN multi-omics: CNV and expression combined |
| **2**, methylation and CNV only (`abl`) | DeepCDR drug | DeepCDR methylation | DualGCN drug | DualGCN CNV |

The weight of a base model in Tables 2 and 4 is the sum of the model-averaging weights of its two arms.

## Base models

> [!IMPORTANT]
> The DeepCDR and DualGCN in this repository are not the original models. For those, use the authors' repositories:
> [DeepCDR](https://github.com/kimmo1019/DeepCDR) and [DualGCN](https://github.com/horsedayday/DualGCN).

Both follow the architectures of their papers, with modifications so that every embedding has 100 dimensions.
`base_models.py` is the exact definition.

**Stated in the paper (Section 4.1)**

- every drug and omics sub-network ends in a 100-unit layer (batch normalization, then tanh);
- the omics sub-networks of each model are combined through one further such layer;
- the gene-expression input of DeepCDR is standardized;
- the CNV and gene-expression inputs of DualGCN are standardized gene by gene, with the mean and standard deviation
  over the D_dom training rows, then multiplied once by the normalized gene-gene adjacency matrix before they enter
  fully connected layers.

**Further detail**

- In DualGCN, CNV and gene expression each have their own sub-network, so that each has its own embedding. The original
  model multiplies by the adjacency matrix before each of its four graph layers; ours does it once, on the input.
- An auxiliary loss is added during training (weight 0.5): besides the model's usual prediction, each omics embedding
  together with the drug embedding must also predict the response through a plain linear layer. This makes every
  embedding informative on its own, which is what the small networks of MEnKF-ANN read. The linear layers are used
  in training only.
- Training: Adam, mean squared error, mini-batches of 1024 (DeepCDR) and 4096 (DualGCN) rows. The learning rate rises
  linearly over the first 3 epochs and then follows a cosine decay to 0.00002 at the last epoch. The weights of the
  epoch with the lowest validation loss are kept.
- After training, the batch-normalization statistics are computed again in one pass over the D_dom training rows with
  dropout switched off. The running averages kept during training lag behind the weights, and this step removes the
  lag. It changes the validation RMSE from 1.205 to 1.188 for DeepCDR and from 1.298 to 1.259 for DualGCN. Both values
  are in the training records (`models/*.json`: `valid_rmse_before_bn_reestimation`, `valid_rmse`).
- Some layer widths and dropout rates differ from the published code.

**Training record** (the base models on their own; these numbers are not reported in the paper)

| Base model | Batch | Learning rate | Epochs run | Best epoch | RMSE, D_dom validation | RMSE, D_tar | Pearson, D_tar |
|---|---|---|---|---|---|---|---|
| DeepCDR | 1024 | 0.001 | 100 | 60 | 1.188 | 1.168 | 0.923 |
| DualGCN | 4096 | 0.002 | 110 | 78 | 1.259 | 1.244 | 0.899 |

Both were trained once, with seed 0, on the D_dom training rows. They never see D_tar. The weights of the best epoch
are saved in `models/`.
