# MEnKF-ANN for cancer drug response prediction

Code, data, trained models and results for the paper

> **A Multi-Arm ANN to Combine Information from Multiple Deep Learners and Attach Uncertainty**
> Ved Piyush, Gayara Demini Fernando, Ruibo Zhang, M. Ryan Weil, Ranadip Pal and Souparno Ghosh

MEnKF-ANN combines two deep learners for cancer drug response, DeepCDR and DualGCN, and gives every prediction a 95 %
prediction interval. Four small neural networks read the embeddings of the two deep learners; a matrix ensemble
Kalman filter fits the four networks and their model-averaging weights together.

The two base models and all the data come from their authors' public repositories:

| Base model | Paper | Original code and data |
|---|---|---|
| DeepCDR | Liu, Hu, Jiang and Zhou. DeepCDR: a hybrid graph convolutional network for predicting cancer drug response. *Bioinformatics* 36 (Supplement 2), i911–i918, 2020 | https://github.com/kimmo1019/DeepCDR |
| DualGCN | Ma, Liu, Li, Zhou, Jiang and Zhang. DualGCN: a dual graph convolutional network model to predict cancer drug response. *BMC Bioinformatics* 23 (Suppl. 4), 2022 | https://github.com/horsedayday/DualGCN |

**The DeepCDR and DualGCN in this repository are not the original models.** We modified both so that every embedding
has 100 dimensions, and retrained them on our split of the data; the changes are listed under
[Settings](#settings). For the original models, please use the two repositories above.

Everything is in this repository: the raw data, the code, the trained base models, their embeddings, all 20 MEnKF-ANN
fits, and the tables and figures of the paper. **One notebook, [`MEnKF_CDRP.ipynb`](MEnKF_CDRP.ipynb), goes from the data
to every table and figure.** As shipped it loads the saved results and takes about 20 seconds. Four switches at its top
rerun any step.

## Results

Performance on the 3,500 test rows, mean ± standard deviation over 10 seeds (Tables 1 and 3 of the paper):

| | RMSPE | Coverage of the 95 % intervals | Width | ρ |
|---|---|---|---|---|
| Scenario 1: all omics | 1.285 ± 0.008 | 96.35 ± 0.72 % | 5.72 ± 0.39 | 0.894 ± 0.002 |
| Scenario 2: methylation and copy number only | 1.288 ± 0.008 | 95.80 ± 0.66 % | 5.49 ± 0.23 | 0.893 ± 0.001 |

Model-averaging weights, mean ± standard deviation over 10 seeds (Tables 2 and 4):

| | DeepCDR | DualGCN |
|---|---|---|
| Scenario 1 | 0.48 ± 0.17 | 0.52 ± 0.17 |
| Scenario 2 | 0.46 ± 0.14 | 0.54 ± 0.14 |

Read these weights with caution. MEnKF-ANN fits only the weighted sum of the four network outputs, so a weight is not
determined separately from the size of its network's output. The weights vary with the seed and are not a measure of
each base model's importance.

Figures 1 to 6 are in [`figures/`](figures) (600 dpi, drawn from the fit with seed 1).

## Quick start

```bash
git clone --depth 1 https://github.com/vedpiyush93-stack/MEnKF_CDRP.git      # about 260 MB to download
cd MEnKF_CDRP
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook MEnKF_CDRP.ipynb                                   # then Run > Run All Cells
```

Without a browser: `jupyter nbconvert --to notebook --execute --output-dir rerun MEnKF_CDRP.ipynb` writes the executed
copy to `rerun/MEnKF_CDRP.ipynb` (a message about a kernel "running over TCP without encryption" can be ignored).

The notebook prints the four tables above and shows the six saved figures. Nothing is trained unless a switch is turned
on. Every file a step produces is saved in the repository, and the notebook checks the saved files against each other:
the saved base-model predictions give the recorded RMSEs, and the saved base-model embeddings give
`embeddings/arms.npz`.

What you need:

- **Python** 3.13 for the notebook as shipped (3.11 for the base models, see [Environment](#environment)), from
  [python.org](https://www.python.org/downloads/), `pyenv` or `conda`. On Windows the environment is activated with
  `.venv\Scripts\activate` in place of `source .venv/bin/activate`. We ran everything on macOS only.
- **Disk:** about 670 MB for the clone (260 MB of history, 410 MB of files) and 370 MB for the Python environment
  (1.6 GB for the base-model environment).
- **Memory:** showing the tables and figures needs little. One MEnKF-ANN fit needs about 2.6 GB and takes 20 seconds
  on our machine. `RERUN_MENKF` runs the 20 fits in parallel, in half as many processes as the computer has cores
  (8 on ours, about 21 GB). With less memory, run fewer at a time: add `workers=2` to the `menkf.run_all(...)` call
  (about 5 GB). The results do not depend on the number of processes.

## The pipeline

| Step | Script | Reads | Writes (saved in the repository) |
|---|---|---|---|
| 1. Data | `prep.py` | `raw/` | `data/prep.npz` |
| 2. Base models: train DeepCDR and DualGCN on D_dom | `base_models.py` | `data/prep.npz` | `models/`: weights, training records, predictions, and the embeddings of the D_tar rows (`*.emb_test.npz`) |
| 3. Embeddings of the D_tar rows, in the form MEnKF-ANN reads | `build_arms.py` | `models/*.emb_test.npz`, `data/local_rows.npz` | `embeddings/arms.npz` |
| 4. MEnKF-ANN: 10 seeds × 2 scenarios | `menkf.py` | `embeddings/arms.npz` | `results/` |
| 5. Tables and figures | notebook, `figures.py` | `results/` | `figures/` |

The data are 86,530 (drug, cell line, log IC50) rows: 208 drugs, 525 cell lines.

| Set | Rows | Used for |
|---|---|---|
| D_dom, training | 55,371 | training DeepCDR and DualGCN |
| D_dom, validation | 13,843 | early stopping of DeepCDR and DualGCN |
| D_tar, first 13,816 rows | 13,816 | fitting MEnKF-ANN |
| D_tar, last 3,500 rows | 3,500 | testing MEnKF-ANN (all reported numbers) |

The base models never see D_tar.

## Rerunning any step

Set a switch to `True` in the first code cell of the notebook and run all cells. Reruns are written to `rerun/` and
never overwrite the saved files. The notebook then prints how far the rerun is from the saved result. The scripts
behave the same way from the command line: all five write to `rerun/` unless another folder is given.

| Switch | What it does | Needs | Time on our machine | What we got |
|---|---|---|---|---|
| `RERUN_MENKF` | refits MEnKF-ANN: 10 seeds × 2 scenarios | `requirements.txt` | 2 minutes (8 processes); 5 minutes with the numpy of `requirements-base.txt` | identical to the saved fits (difference 0) |
| `CHECK_BASE` | loads the saved DeepCDR and DualGCN weights and recomputes the embeddings | `requirements-base.txt` | 2 minutes | identical to the saved embeddings (difference 0) |
| `REBUILD_DATA` | rebuilds `data/prep.npz` from `raw/` (unpacks `raw/omics_lookup_models.zip` next to it, 139 MB) | `requirements-base.txt` | under a minute | identical to the saved file |
| `REDRAW_FIGURES` | draws Figures 1 to 6 again from the saved fits | `requirements.txt` | 10 seconds | byte-identical to the saved figures |
| `RETRAIN_BASE` | retrains DeepCDR and DualGCN, re-extracts the embeddings, refits MEnKF-ANN | `requirements-base.txt` | about an hour (GPU): 18 minutes for DeepCDR, 32 for DualGCN, then the embeddings and the fits | a retrained model is not identical to the saved one (see [Reproducibility](#reproducibility)) |

To use a switch that needs TensorFlow, install `requirements-base.txt` instead (see [Environment](#environment)) and start
the notebook from that environment. It runs everything.

### The same steps from the command line

```bash
python prep.py                                                          # 1. data  -> rerun/data/prep.npz
python base_models.py --model cdr --batch 1024 --lr 1e-3 --epochs 100 --data rerun/data/prep.npz --outdir rerun/models   # 2. DeepCDR
python base_models.py --model gcn --batch 4096 --lr 2e-3 --epochs 110 --data rerun/data/prep.npz --outdir rerun/models   # 2. DualGCN
python build_arms.py rerun/models rerun/embeddings/arms.npz              # 3. embeddings
python menkf.py --scenario all --seed 1 --arms rerun/embeddings/arms.npz # 4. one MEnKF-ANN fit -> rerun/results
python -c "import menkf; menkf.run_all(arms='rerun/embeddings/arms.npz', outdir='rerun/results')"   # 4. all 20 fits
python -c "import figures; figures.make('rerun/results', 'rerun/figures')"   # 5. figures
```

`--scenario all` is Scenario 1 and `--scenario abl` is Scenario 2.

Written like this, every step reads what the step before it wrote into `rerun/`, so the chain really uses the retrained
base models. Step 1 also prints whether the rebuilt data equal the saved `data/prep.npz`. Without `--data` and `--arms`
the scripts read the saved files (`data/prep.npz`, `embeddings/arms.npz`): to refit MEnKF-ANN on the saved embeddings,
which reproduces the paper exactly, run step 4 alone and leave `--arms` out. Step 3 reads the `*.emb_test.npz` files
that `base_models.py` writes for both models, when it trains them and when it loads saved weights (`--eval-weights`).
Those of the saved models are in `models/`, so `python build_arms.py` alone rebuilds the embeddings into
`rerun/embeddings/arms.npz` and prints whether they equal the saved `embeddings/arms.npz`. Step 5 needs the fits of
seed 1 for both scenarios.

## What is in each folder

| Path | Content |
|---|---|
| `MEnKF_CDRP.ipynb` | the notebook: data → base models → embeddings → MEnKF-ANN → Tables 1 to 4 → Figures 1 to 6 |
| `menkf.py` | MEnKF-ANN: the filter, the stopping rule, the prediction intervals |
| `base_models.py` | DeepCDR and DualGCN with 100-dimensional embeddings: training, or loading saved weights |
| `build_arms.py` | puts the embeddings into the four arms of each scenario |
| `figures.py` | draws Figures 1 to 6 |
| `prep.py` | builds `data/prep.npz` from `raw/` |
| `raw/` | the raw input files (27 MB) |
| `data/prep.npz` | every input of the base models (95 MB) |
| `data/local_rows.npz` | the order of the D_tar rows used in the paper (`perm`): the first 13,816 train MEnKF-ANN, the last 3,500 are the test rows |
| `models/` | DeepCDR and DualGCN: trained weights (`*.weights.h5`), training records (`*.json`), predictions on the D_dom training, D_dom validation and D_tar rows (`*.pred_*.npy`) and the embeddings of the D_tar rows (`*.emb_test.npz`) |
| `embeddings/arms.npz` | the four 100-dimensional embeddings of every D_tar row, for both scenarios |
| `results/` | the 20 MEnKF-ANN fits: metrics and the path of every update (`*.json`), test predictions and interval limits (`*.npz`), and the fitted ensembles of seed 1 (`*_ensemble.npy`) |
| `figures/` | Figures 1 to 6 of the paper, 600 dpi |
| `environment/` | the full package lists of the two environments |

### Raw data (`raw/`)

The raw data were taken from the DeepCDR and DualGCN repositories linked at the top, which collected them from the
GDSC, CCLE, PubChem and STRING databases. We only changed the file formats. Please cite the two papers and these
databases when you use the data.

Two inputs are fixed and are not produced by any script or seed in this repository: the division of the 86,530 rows
into D_dom and D_tar (`raw/D_dom_pairs.csv`, `raw/D_tar_pairs.csv`), and the order of the D_tar rows, which decides
the 13,816 rows that train MEnKF-ANN and the 3,500 test rows (`perm` in `data/local_rows.npz`). Both were drawn once
when the study began, and every rerun starts from them.

| File | Content | Taken from | Database |
|---|---|---|---|
| `drugs_cell_lines_ic50.csv` | log IC50 of every (drug, cell line) pair | DeepCDR repository | GDSC |
| `gdsc_drug_list.csv` | the drugs and their PubChem ids (unchanged file) | DeepCDR and DualGCN repositories | GDSC |
| `drugs_smile_strings.csv` | SMILES string of every drug | DeepCDR repository | PubChem |
| `drug_gcn_features.pickle`, `drug_gcn_normalized_adj_mats.pickle` | molecular graph of every drug: 75 features per atom, and the normalised adjacency matrix | DeepCDR repository | computed from the SMILES strings |
| `omics_lookup_models.zip` | omics profiles of every cell line, stored as Keras look-up models: methylation and mutation; gene expression and copy number | DeepCDR repository; DualGCN repository | CCLE |
| `common_genes.pickle` | the 691 of DualGCN's 697 genes that we use for expression and copy number | DualGCN repository | |
| `PPI_network.txt` | protein-protein interaction network of the genes (unchanged file) | DualGCN repository | STRING |
| `D_dom_pairs.csv`, `D_tar_pairs.csv` | which (cell line, drug) pairs are in D_dom and which in D_tar; `Cell_Line` is the DepMap id of the cell line and `Drug_ID` the PubChem id of the drug | this study | |

### Processed data (`data/prep.npz`)

| Array | Shape | Content |
|---|---|---|
| `drug_feat`, `drug_adj` | (208, 100, 75), (208, 100, 100) | atom features and adjacency matrix of each drug |
| `expr`, `methy`, `mut`, `cnv` | (525, 691), (525, 808), (525, 34673), (525, 691) | omics profiles of each cell line |
| `ppi` | (691, 691) | normalised gene-gene adjacency matrix of the 691 genes (DualGCN) |
| `drugs`, `cells` | 208, 525 | drug ids and cell-line ids |
| `train_d`, `train_c`, `train_y` | 55,371 | drug index, cell-line index and log IC50 of the D_dom training rows |
| `valid_d`, `valid_c`, `valid_y` | 13,843 | the same for the D_dom validation rows |
| `test_d`, `test_c`, `test_y` | 17,316 | the same for the D_tar rows |

## Settings

MEnKF-ANN (`menkf.PAPER`, Section 4 of the paper):

| Setting | Value |
|---|---|
| Ensemble size N | 3000 |
| σ²_fudge | 0.02 |
| σ²_ANNs | 0.1 |
| σ²_AvgWeights | 0.25 |
| σ²_TargetVar | 0.01 |
| Batch size | 2500 rows |
| Each of the four networks | 100 inputs → 8 hidden units (linear, no activation function) → 1 output |
| Batches | the 13,816 training rows are split at random into five batches of 2500 rows and one of 1316; each pass goes through the six batches in a new random order |
| Stopping rule | a reference training RMSE is replaced whenever an update is at least 1 % below it; stop after 6 successive updates (one pass) without a replacement; report the update with the lowest training RMSE |
| Prediction | mean of the predictions of the N ensemble members |
| 95 % interval | from the 2.5th to the 97.5th percentile of the predictions of the N ensemble members |
| Coverage, width | share of the test rows whose observed response lies inside their interval; mean length of the intervals |
| Seeds | 1 to 10, for each scenario; the seed fixes the initial ensemble, the batches and their order, and the perturbations |

The four arms:

| Scenario | Arm 1 | Arm 2 | Arm 3 | Arm 4 |
|---|---|---|---|---|
| 1 (`all`) | DeepCDR drug | DeepCDR multi-omics (methylation, mutation and expression combined) | DualGCN drug | DualGCN multi-omics (copy number and expression combined) |
| 2 (`abl`) | DeepCDR drug | DeepCDR methylation | DualGCN drug | DualGCN copy number |

Base models. Compared with the original DeepCDR and DualGCN (links at the top), ours have these modifications, so that
every embedding has 100 dimensions and no dimension reduction is needed:

- every drug and omics sub-network ends in a 100-unit layer (batch normalization, then tanh);
- the omics sub-networks of each model are combined by one more such layer;
- an auxiliary loss is added during training (weight 0.5): besides the model's usual prediction, each omics embedding
  together with the drug embedding must also predict the response through a plain linear layer. This makes every
  embedding informative on its own, which is what the small networks of MEnKF-ANN read. The linear layers are used
  in training only;
- the gene-expression input of DeepCDR is standardized;
- in DualGCN, copy number and gene expression each have their own sub-network, so that each has its own embedding.
  Both are standardized gene by gene, with the mean and standard deviation over the D_dom training rows; the same
  numbers are used for the validation and D_tar rows. The standardized profile is multiplied once by the normalised
  gene-gene adjacency matrix and then goes through fully connected layers. The original model multiplies by the
  adjacency matrix before each of its four graph layers;
- training: Adam, mean squared error, mini-batches of 1024 (DeepCDR) and 4096 (DualGCN) rows. The learning rate rises
  linearly over the first 3 epochs to the value in the table below and then follows a cosine decay to 0.00002 at the
  last epoch. The weights of the epoch with the lowest validation loss are kept;
- after training, the batch-normalization statistics are computed again in one pass over the D_dom training rows with
  dropout switched off. The running averages kept during training lag behind the weights, and this step removes the
  lag. It changes the validation RMSE from 1.205 to 1.188 for DeepCDR and from 1.298 to 1.259 for DualGCN. Both values
  are in the training records in `models/` (`valid_rmse_before_bn_reestimation`, `valid_rmse`); the table below gives
  the second;
- some layer widths and dropout rates also differ from the published code. `base_models.py` is the exact definition.

| Base model | Batch | Learning rate | Epochs run | Best epoch | RMSE, D_dom validation | RMSE, D_tar | Pearson, D_tar |
|---|---|---|---|---|---|---|---|
| DeepCDR | 1024 | 0.001 | 100 | 60 | 1.188 | 1.168 | 0.923 |
| DualGCN | 4096 | 0.002 | 110 | 78 | 1.259 | 1.244 | 0.899 |

Both were trained once with seed 0. The weights of the best epoch are saved in `models/`.

## Environment

Two environments were used. The exact versions are pinned in the two requirement files.

| | Used for | Python | Main packages |
|---|---|---|---|
| `requirements.txt` | MEnKF-ANN, tables, figures, notebook | 3.13.0 | numpy 2.5.2, scipy 1.18.1, matplotlib 3.11.1 |
| `requirements-base.txt` | DeepCDR and DualGCN (it also runs everything else) | 3.11.15 | tensorflow 2.15.1, tensorflow-metal 1.1.0, keras 2.15.0, numpy 1.26.4, scipy 1.17.1 |

```bash
# everything, including the base models
python3.11 -m venv .venv-base && source .venv-base/bin/activate
pip install -r requirements-base.txt
jupyter notebook MEnKF_CDRP.ipynb
```

`environment/` lists every package of the two environments, with versions: `base-models-python3.11.15-freeze.txt` is
the environment the base models were trained in, `menkf-python3.13.0-freeze.txt` is a new environment built from
`requirements.txt`. `tensorflow-metal` is the Apple GPU backend and is installed on Apple-silicon Macs only. On other machines
TensorFlow uses its own CPU or GPU backend; add `--device cpu` to the `base_models.py` commands to force the CPU.

Hardware and system used for every number in the paper:

| | |
|---|---|
| Computer | MacBook Pro (Mac16,5) |
| Chip | Apple M4 Max: 16 CPU cores (12 performance, 4 efficiency), 40-core GPU |
| Memory | 128 GB |
| System | macOS 27.2.1 |
| Base models | trained on the GPU (tensorflow-metal) |
| MEnKF-ANN | CPU, numpy with Apple's Accelerate library |

## Reproducibility

Every random number is drawn from a seed. This is what we checked, and what we found:

| Check | Result |
|---|---|
| MEnKF-ANN refitted on the same machine, same environment | identical: every prediction and interval limit of all 20 fits (difference 0) |
| MEnKF-ANN refitted in a new environment built from `requirements.txt` | identical (difference 0) |
| Notebook run in a new environment built from `requirements-base.txt`, with `RERUN_MENKF`, `CHECK_BASE` on | runs without error; results in the next two rows |
| MEnKF-ANN refitted with the other environment (numpy 1.26.4 instead of 2.5.2) | same tables; every fit stops at the same update; predictions and interval limits differ by at most 2.7e-12 |
| Saved base-model weights loaded again, embeddings recomputed | identical to `embeddings/arms.npz` (difference 0) |
| `data/prep.npz` rebuilt from `raw/` | identical |
| Division into D_dom and D_tar, and the order of the D_tar rows | given as files (`raw/D_*_pairs.csv`, `data/local_rows.npz`); they cannot be drawn again |
| Base models retrained with the same seed on the GPU | **not identical**, see below |

**Base models.** A retrained base model does not land on the saved one, even with the same seed. The models are
trained on the GPU, and GPU arithmetic is not bit-reproducible: sums are accumulated in a different order from run to
run, the differences are tiny at first and grow during training. In a short test, two runs on the CPU (`--device cpu`)
with the same seed gave identical weights, and two runs on the GPU did not. CPU training is slower and was not used
for the paper.

**For exact reproducibility, use the saved weights in `models/`.** This is what the notebook does as shipped. Every
number in the paper is computed from them, and they reproduce exactly. A retrained model gives slightly different
embeddings, and so the MEnKF-ANN results can change slightly. We retrained DeepCDR with the same seed on the same
machine and stopped after 72 of the 100 epochs; it followed the saved run closely but not exactly:

| Epoch | Saved model: validation RMSE | Retrained model: validation RMSE |
|---|---|---|
| 1 | 3.3318 | 3.3263 |
| 30 | 1.3502 | 1.3846 |
| 60 | 1.2049 | 1.2290 |

**Other machines.** We ran everything on the machine above only. On another computer, operating system, numpy version
or linear-algebra library, the MEnKF-ANN results can differ in the last digits, because floating-point sums are
rounded differently. The differences between seeds (the ± in the tables) are far larger than this.

## Using a trained MEnKF-ANN

```python
import numpy as np, menkf
ens = np.load("results/all_seed1_ensemble.npy")              # 3000 members x 3276 parameters, Scenario 1, seed 1
X_train, y_train, X_test, y_test = menkf.load("embeddings/arms.npz", "all")   # X_*: the four embeddings of the rows
pred, lower, upper = menkf.predict(ens, X_test)              # prediction and 95 % interval of every test row
saved = np.load("results/all_seed1.npz")                    # the saved fit holds the test rows in the order saved["rows"]:
assert np.array_equal(pred[saved["rows"]], saved["pred"])   # the same numbers, in that order
```

## License

The code in this repository is released under the MIT License (see `LICENSE`). The files in `raw/` and the arrays
built from them in `data/` come from the DeepCDR and DualGCN repositories and from GDSC, CCLE, PubChem and STRING
(see the tables above); they remain under the terms of their sources.

Questions: please open an issue in this repository.
