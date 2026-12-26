<div align="center">

# MEnKF-ANN

**Combine several deep learners and attach uncertainty to the combined prediction**

Code, data, trained models and results for the paper<br>
<b><i>A Multi-Arm ANN to Combine Information from Multiple Deep Learners and Attach Uncertainty</i></b><br>
Ved Piyush · Gayara Demini Fernando · Ruibo Zhang · M. Ryan Weil · Ranadip Pal · Souparno Ghosh

![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![NumPy 2.5.2](https://img.shields.io/badge/numpy-2.5.2-4D77CF?logo=numpy&logoColor=white)
![TensorFlow 2.15](https://img.shields.io/badge/base%20models-tensorflow%202.15-FF6F00?logo=tensorflow&logoColor=white)
![Refit: difference 0](https://img.shields.io/badge/refit%20vs%20saved%20fits-difference%200-2ea44f)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

[Results](#results) · [Reproduce the paper](#reproduce-the-paper) · [New runs](#new-runs) · [What is where](#what-is-where) · [Details](#details)

</div>

## What it does

MEnKF-ANN takes two trained deep learners for cancer drug response, DeepCDR and DualGCN, and combines them. Four small
neural networks (ANNs) read the embeddings of the two models, and a matrix ensemble Kalman filter fits the four
networks and their model-averaging weights together. The filter carries an ensemble of 3000 fitted models, so every
prediction comes with a 95 % prediction interval.

The data are 86,530 responses (log IC50) of 208 drugs on 525 cell lines. DeepCDR and DualGCN are trained on one part,
D_dom (69,214 rows). MEnKF-ANN is fitted on 13,816 rows of the other part, D_tar, and tested on its remaining 3,500
rows. The base models never see D_tar.

```mermaid
flowchart LR
    IN(["drug + cell line"]):::io

    subgraph CDR["DeepCDR"]
        C1["drug embedding"]:::cdr
        C2["omics embedding"]:::cdr
    end
    subgraph GCN["DualGCN"]
        G1["drug embedding"]:::gcn
        G2["omics embedding"]:::gcn
    end
    subgraph FILTER["MEnKF-ANN"]
        A1["ANN 1"]:::ann
        A2["ANN 2"]:::ann
        A3["ANN 3"]:::ann
        A4["ANN 4"]:::ann
    end

    IN --> C1 & C2 & G1 & G2
    C1 --> A1
    C2 --> A2
    G1 --> A3
    G2 --> A4
    A1 & A2 & A3 & A4 --> AVG{{"model averaging"}}:::avg
    AVG --> OUT(["prediction + 95 % interval"]):::io

    classDef io fill:#334155,stroke:#334155,color:#ffffff
    classDef cdr fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef gcn fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef ann fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef avg fill:#fce7f3,stroke:#db2777,color:#831843
```

> [!IMPORTANT]
> The DeepCDR and DualGCN in this repository are not the original models. Both were modified so that every embedding
> has 100 dimensions, and retrained on our split of the data ([what changed](docs/method.md#base-models)). For the
> originals, use the authors' repositories: [DeepCDR](https://github.com/kimmo1019/DeepCDR) and
> [DualGCN](https://github.com/horsedayday/DualGCN).

## Results

Tables 1 to 4 of the paper: the 3,500 test rows, mean ± standard deviation over 10 seeds.

| | RMSPE | Coverage | Width | ρ | Weight of DeepCDR | Weight of DualGCN |
|---|---|---|---|---|---|---|
| **Scenario 1**: all omics | 1.285 ± 0.008 | 96.35 ± 0.72 % | 5.72 ± 0.39 | 0.894 ± 0.002 | 0.48 ± 0.17 | 0.52 ± 0.17 |
| **Scenario 2**: methylation and CNV only | 1.288 ± 0.008 | 95.80 ± 0.66 % | 5.49 ± 0.23 | 0.893 ± 0.001 | 0.46 ± 0.14 | 0.54 ± 0.14 |

<p align="center">
  <img src="figures/scatter_all_feats.PNG" width="39%" alt="Figure 1: predictions against observed log IC50, Scenario 1">
  <img src="figures/CIs_all_feats.PNG" width="56%" alt="Figure 2: 95 % prediction intervals of the test samples, Scenario 1">
</p>
<p align="center"><sub><b>Figures 1 and 2 of the paper</b> (Scenario 1, seed 1): predictions against the observed log IC50, and the 95 % prediction
intervals of the 3,500 test samples, ordered by their observed response. All six figures are in <a href="figures">figures/</a>.</sub></p>

> [!NOTE]
> Read the model-averaging weights with caution. MEnKF-ANN fits only the weighted sum of the four network outputs, so a
> weight is not determined separately from the size of its network's output. The weights vary with the seed and are not
> a measure of each base model's importance.

## Reproduce the paper

Everything the paper reports is saved here: the data, the trained base models, their embeddings, all 20 fits, the
tables and the figures. One command checks them, and one more recomputes them.

**1. Get it**

```bash
git clone --depth 1 https://github.com/vedpiyush93-stack/MEnKF_CDRP.git      # about 260 MB
cd MEnKF_CDRP
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**2. Run it**

| You want | Run | Time | You get |
|---|---|---|---|
| The tables of the paper | `python reproduce.py` | 1 second | Tables 1 to 4 from the saved fits, checked against the printed ones |
| To recompute everything yourself | `python reproduce.py --refit` | 3 minutes | the 20 fits and Figures 1 to 6 again, compared with the saved ones |
| To see every step | `jupyter notebook MEnKF_CDRP.ipynb` | 20 seconds | the pipeline from data to figures in one notebook, with the paper's tables and captions |

`python reproduce.py --refit` ends like this:

```text
                                        RMSPE           Coverage (%)    Width           ρ               DeepCDR weight  DualGCN weight  as in the paper
Scenario 1 (all omics)                  1.285 ± 0.008   96.35 ± 0.72    5.72 ± 0.39     0.894 ± 0.002   0.48 ± 0.17     0.52 ± 0.17     yes
Scenario 2 (methylation and CNV only)   1.288 ± 0.008   95.80 ± 0.66    5.49 ± 0.23     0.893 ± 0.001   0.46 ± 0.14     0.54 ± 0.14     yes

Tables 1 to 4 equal the tables printed in the paper: yes
Refits against the saved fits, every test prediction and interval limit of the 20 fits: largest difference 0.0e+00
Figures 1 to 6 redrawn in rerun/figures: 6 of 6 byte-identical to the saved files in figures/
```

A rerun never overwrites a saved file: everything it produces goes to `rerun/`. Each fit needs about 2.6 GB of memory
and the fits run in parallel; with less memory add `--workers 2`.

**3. From the raw files** (optional, needs TensorFlow)

```bash
python3.11 -m venv .venv-base && source .venv-base/bin/activate
pip install -r requirements-base.txt
python reproduce.py --from-raw
```

This rebuilds the data from `raw/`, recomputes the embeddings from the saved DeepCDR and DualGCN weights, refits
MEnKF-ANN and redraws the figures, and compares each step with the saved files. It takes about 8 minutes.

> [!NOTE]
> **How exact is exact?** On our machine, with `requirements.txt`, a refit equals the saved fits in every digit
> (difference 0). In the TensorFlow environment, which has an older numpy, the tables are the same and the predictions
> differ by at most 2.7e-12. On another computer the last digits can differ. The base models themselves are the one
> thing that cannot be retrained to the same numbers, so the saved weights are used.
> [Reproducibility](docs/reproducibility.md) has the full list of checks.

## New runs

Everything below writes to `rerun/` and leaves the saved results alone.

**Other seeds, other settings**

```bash
python menkf.py --scenario all --seed 11                 # one new fit of Scenario 1 (--scenario abl: Scenario 2)
```

```python
import menkf
menkf.run("all", seed=1, size_ens=1000, fudging_var=0.05, outdir="rerun/my_settings")   # any setting of menkf.PAPER
menkf.run_all(seeds=range(11, 21), outdir="rerun/more_seeds")                           # 10 more seeds × 2 scenarios
```

In a script file, call `run_all` under `if __name__ == "__main__":`, because it starts worker processes.

**Predict with a fitted ensemble**

```python
import numpy as np, menkf
ens = np.load("results/all_seed1_ensemble.npy")                               # Scenario 1, seed 1: 3000 members
X_train, y_train, X_test, y_test = menkf.load("embeddings/arms.npz", "all")   # X: the four embeddings of the rows
pred, lower, upper = menkf.predict(ens, X_test)                               # prediction and 95 % interval per row
```

<details>
<summary><b>Retrain DeepCDR and DualGCN, then refit</b> (about an hour on a GPU, needs TensorFlow)</summary>

<br>

```bash
python prep.py                                                               # 1. data       → rerun/data/prep.npz
python base_models.py --model cdr --batch 1024 --lr 1e-3 --epochs 100 \
       --data rerun/data/prep.npz --outdir rerun/models                      # 2. DeepCDR    → rerun/models
python base_models.py --model gcn --batch 4096 --lr 2e-3 --epochs 110 \
       --data rerun/data/prep.npz --outdir rerun/models                      # 2. DualGCN    → rerun/models
python build_arms.py rerun/models rerun/embeddings/arms.npz                  # 3. embeddings → rerun/embeddings/arms.npz
python -c "import menkf; menkf.run_all(arms='rerun/embeddings/arms.npz')"    # 4. 20 fits    → rerun/results
python reproduce.py --results rerun/results                                  # 5. tables
python figures.py rerun/results rerun/figures                                # 5. figures    → rerun/figures
```

Every step reads what the step before it wrote into `rerun/`. A retrained base model does not land on the saved one,
even with the same seed, because GPU arithmetic is not bit-reproducible. The new tables will be close to the paper's,
not equal ([why](docs/reproducibility.md#base-models)). The same chain is the `RETRAIN_BASE` switch of the notebook.

</details>

<details>
<summary><b>Your own embeddings</b></summary>

<br>

MEnKF-ANN needs one file with the response and four 100-dimensional embeddings of every row:

```python
import numpy as np, menkf
np.savez("my_arms.npz", y=y, mine_1=E1, mine_2=E2, mine_3=E3, mine_4=E4)   # y: (n,)   E1 … E4: (n, 100)
menkf.TRAIN, menkf.TEST = slice(0, 4000), slice(4000, 5000)                # rows to fit on, rows to test on
menkf.run("mine", seed=1, arms="my_arms.npz", save_ensemble=True)          # → rerun/results/mine_seed1.*
```

</details>

## What is where

| Step | Script | Saved output |
|---|---|---|
| 1. Data | `prep.py` | `data/prep.npz` |
| 2. Base models, trained on D_dom | `base_models.py` | `models/` |
| 3. Embeddings of the D_tar rows | `build_arms.py` | `embeddings/arms.npz` |
| 4. MEnKF-ANN, 10 seeds × 2 scenarios | `menkf.py` | `results/` |
| 5. Tables and figures | `reproduce.py`, `figures.py` | `figures/` |

```text
MEnKF_CDRP
├── reproduce.py           one command: tables, refits, figures, checks
├── MEnKF_CDRP.ipynb       the same step by step, with switches to rerun any step
├── menkf.py               MEnKF-ANN: the filter, the stopping rule, the prediction intervals
├── base_models.py         DeepCDR and DualGCN with 100-dimensional embeddings: train, or load saved weights
├── build_arms.py          embeddings → the four arms of each scenario
├── figures.py             Figures 1 to 6
├── prep.py                raw/ → data/prep.npz
├── raw/                   raw inputs from GDSC, CCLE, PubChem and STRING
├── data/                  inputs of the base models; the row order of D_tar
├── models/                trained DeepCDR and DualGCN: weights, training records, predictions, embeddings
├── embeddings/            arms.npz: the four embeddings of every D_tar row, for both scenarios
├── results/               the 20 fits: metrics, test predictions, interval limits, the ensembles of seed 1
├── figures/               Figures 1 to 6 of the paper, 600 dpi
└── docs/                  method and settings, data, reproducibility
```

| In the paper | Here |
|---|---|
| Tables 1 and 2 (Scenario 1) | `results/all_seed*.json` → `python reproduce.py` |
| Tables 3 and 4 (Scenario 2) | `results/abl_seed*.json` → `python reproduce.py` |
| Figures 1, 2, 3 (Scenario 1, seed 1) | `figures/scatter_all_feats.PNG`, `CIs_all_feats.PNG`, `resisds_all_with_axes_new.PNG` |
| Figures 4, 5, 6 (Scenario 2, seed 1) | `figures/scatter_ablations.PNG`, `CIs_ablations.PNG`, `resids_ablations_with_axes_new.PNG` |
| Settings of MEnKF-ANN (Section 4.2) | `menkf.PAPER`, [Method and settings](docs/method.md) |
| Modifications of the base models (Section 4.1) | `base_models.py`, [Method and settings](docs/method.md#base-models) |

## Details

| | |
|---|---|
| [**Method and settings**](docs/method.md) | every setting of MEnKF-ANN, the stopping rule, the four arms, how the base models differ from the originals |
| [**Data**](docs/data.md) | the dataset and its split, where each raw file comes from, what every saved file holds |
| [**Reproducibility**](docs/reproducibility.md) | what we checked and found, the two environments, the machine, time and memory |

## Credits and license

The base models and the data come from their authors' public repositories. Please cite them when you use this code.

| | Paper | Repository |
|---|---|---|
| DeepCDR | Liu, Hu, Jiang and Zhou. *Bioinformatics* 36 (Supplement 2), i911–i918, 2020 | [kimmo1019/DeepCDR](https://github.com/kimmo1019/DeepCDR) |
| DualGCN | Ma, Liu, Li, Zhou, Jiang and Zhang. *BMC Bioinformatics* 23 (Suppl. 4), 129, 2022 | [horsedayday/DualGCN](https://github.com/horsedayday/DualGCN) |

The code is released under the [MIT License](LICENSE). The files in `raw/` and `data/` remain under the terms of their
sources ([Data](docs/data.md#license-of-the-data)).

Questions: please open an issue.
