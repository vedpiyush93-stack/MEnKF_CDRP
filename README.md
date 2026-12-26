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
    AVG --> OUT(["prediction<br/>95 % interval"]):::io

    classDef io fill:#334155,stroke:#334155,color:#ffffff
    classDef cdr fill:#bfdbfe,stroke:#2563eb,color:#1e3a8a
    classDef gcn fill:#bbf7d0,stroke:#16a34a,color:#14532d
    classDef ann fill:#fde68a,stroke:#d97706,color:#78350f
    classDef avg fill:#fbcfe8,stroke:#db2777,color:#831843
    style CDR fill:#eff6ff,stroke:#93c5fd,color:#1e3a8a
    style GCN fill:#f0fdf4,stroke:#86efac,color:#14532d
    style FILTER fill:#fffbeb,stroke:#fcd34d,color:#78350f
```

The data are 86,530 responses (log IC50) of 208 drugs on 525 cell lines. DeepCDR and DualGCN are trained on one part,
D_dom (69,214 rows). MEnKF-ANN is fitted on 13,816 rows of the other part, D_tar, and tested on its remaining 3,500
rows. The base models never see D_tar.

> [!IMPORTANT]
> The DeepCDR and DualGCN in this repository are not the original models. Both were modified so that every embedding
> has 100 dimensions, and retrained on our split of the data ([what changed](docs/method.md#base-models)). For the
> originals, use the authors' repositories: [DeepCDR](https://github.com/kimmo1019/DeepCDR) and
> [DualGCN](https://github.com/horsedayday/DualGCN).

## Results

The 3,500 test rows, mean ± standard deviation over 10 seeds.

| | Scenario 1<br><sub>all omics</sub> | Scenario 2<br><sub>methylation and CNV only</sub> | In the paper |
|---|:---:|:---:|:---:|
| **RMSPE** | 1.285 ± 0.008 | 1.288 ± 0.008 | Tables 1, 3 |
| **Coverage** of the 95 % intervals | 96.35 ± 0.72 % | 95.80 ± 0.66 % | Tables 1, 3 |
| **Width** of the intervals | 5.72 ± 0.39 | 5.49 ± 0.23 | Tables 1, 3 |
| **ρ** | 0.894 ± 0.002 | 0.893 ± 0.001 | Tables 1, 3 |
| **Weight of DeepCDR** | 0.48 ± 0.17 | 0.46 ± 0.14 | Tables 2, 4 |
| **Weight of DualGCN** | 0.52 ± 0.17 | 0.54 ± 0.14 | Tables 2, 4 |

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
git clone --depth 1 https://github.com/vedpiyush93-stack/MEnKF_CDRP.git   # about 260 MB
cd MEnKF_CDRP
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**2. Run it**

| Run | Time | What you get |
|---|---|---|
| `python reproduce.py` | 1 second | Tables 1 to 4 from the saved fits, checked against the paper |
| `python reproduce.py --refit` | 3 minutes | all 20 fits and Figures 1 to 6 computed again and compared with the saved ones |
| `jupyter notebook MEnKF_CDRP.ipynb` | 20 seconds | every step from the data to the figures, with the paper's tables and captions |

`python reproduce.py --refit` ends like this:

```text
                     Scenario 1        Scenario 2        as in the paper
RMSPE                1.285 ± 0.008     1.288 ± 0.008     yes
Coverage (%)         96.35 ± 0.72      95.80 ± 0.66      yes
Width                5.72 ± 0.39       5.49 ± 0.23       yes
ρ                    0.894 ± 0.002     0.893 ± 0.001     yes
Weight of DeepCDR    0.48 ± 0.17       0.46 ± 0.14       yes
Weight of DualGCN    0.52 ± 0.17       0.54 ± 0.14       yes

Tables 1 to 4 equal the tables printed in the paper: yes
Refits against the saved fits (every test prediction and interval limit of the 20 fits):
    largest difference 0.0e+00
Figures 1 to 6 redrawn in rerun/figures: 6 of 6 byte-identical to figures/
```

A rerun never overwrites a saved file: everything it produces goes to `rerun/`. Each fit needs about 2.6 GB of memory
and the fits run in parallel; with less memory add `--workers 2`.

**3. From the raw files** (optional, needs TensorFlow, 8 minutes)

```bash
python3.11 -m venv .venv-base && source .venv-base/bin/activate
pip install -r requirements-base.txt
python reproduce.py --from-raw
```

This rebuilds the data from `raw/`, recomputes the embeddings from the saved DeepCDR and DualGCN weights, refits
MEnKF-ANN and redraws the figures, and compares each step with the saved files.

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
# one new fit of Scenario 1 (--scenario abl: Scenario 2)
python menkf.py --scenario all --seed 11
```

```python
import menkf

# any setting of menkf.PAPER can be changed
menkf.run("all", seed=1, size_ens=1000, fudging_var=0.05, outdir="rerun/my_settings")

# 10 more seeds for both scenarios, in parallel
menkf.run_all(seeds=range(11, 21), outdir="rerun/more_seeds")
```

In a script file, call `run_all` under `if __name__ == "__main__":`, because it starts worker processes.

**Predict with a fitted ensemble**

```python
import numpy as np, menkf

# the fitted ensemble of Scenario 1, seed 1: 3000 members
ens = np.load("results/all_seed1_ensemble.npy")
X_train, y_train, X_test, y_test = menkf.load("embeddings/arms.npz", "all")

# prediction and 95 % interval limits of every row
pred, lower, upper = menkf.predict(ens, X_test)
```

<details>
<summary><b>Retrain DeepCDR and DualGCN, then refit</b> (about an hour on a GPU, needs TensorFlow)</summary>

<br>

```bash
# 1. data, written to rerun/data/prep.npz
python prep.py

# 2. the two base models, written to rerun/models
python base_models.py --model cdr --batch 1024 --lr 1e-3 --epochs 100 \
       --data rerun/data/prep.npz --outdir rerun/models
python base_models.py --model gcn --batch 4096 --lr 2e-3 --epochs 110 \
       --data rerun/data/prep.npz --outdir rerun/models

# 3. their embeddings, in the form MEnKF-ANN reads
python build_arms.py rerun/models rerun/embeddings/arms.npz

# 4. the 20 fits, written to rerun/results
python -c "import menkf; menkf.run_all(arms='rerun/embeddings/arms.npz')"

# 5. tables and figures
python reproduce.py --results rerun/results
python figures.py rerun/results rerun/figures
```

Every step reads what the step before it wrote into `rerun/`. A retrained base model does not land on the saved one,
even with the same seed, because GPU arithmetic is not bit-reproducible. The new tables will be close to the paper's,
not equal ([why](docs/reproducibility.md#base-models)). The same chain is the `RETRAIN_BASE` switch of the notebook.

</details>

<details>
<summary><b>Your own embeddings</b></summary>

<br>

MEnKF-ANN needs one file with the response `y` (n values) and four embeddings `E1` to `E4` of every row (each n × 100):

```python
import numpy as np, menkf

np.savez("my_arms.npz", y=y, mine_1=E1, mine_2=E2, mine_3=E3, mine_4=E4)
# rows to fit on, rows to test on
menkf.TRAIN, menkf.TEST = slice(0, 4000), slice(4000, 5000)
menkf.run("mine", seed=1, arms="my_arms.npz", save_ensemble=True)
```

The fit is written to `rerun/results/mine_seed1.*`.

</details>

## What is where

```text
MEnKF_CDRP
├── reproduce.py        one command: tables, refits, figures, checks
├── MEnKF_CDRP.ipynb    the same step by step, with switches to rerun any step
│
├── prep.py             step 1  raw/ → data/prep.npz
├── base_models.py      step 2  DeepCDR and DualGCN, trained on D_dom → models/
├── build_arms.py       step 3  embeddings of the D_tar rows → embeddings/arms.npz
├── menkf.py            step 4  MEnKF-ANN, 10 seeds × 2 scenarios → results/
├── figures.py          step 5  Figures 1 to 6 → figures/
│
├── raw/                raw inputs from GDSC, CCLE, PubChem and STRING
├── data/               inputs of the base models; the row order of D_tar
├── models/             weights, training records, predictions, embeddings
├── embeddings/         arms.npz: the four embeddings of every D_tar row
├── results/            the 20 fits: metrics, predictions, intervals, ensembles
├── figures/            Figures 1 to 6 of the paper, 600 dpi
└── docs/               method and settings, data, reproducibility
```

| In the paper | Here |
|---|---|
| Tables 1 and 2 (Scenario 1) | `results/all_seed*.json` |
| Tables 3 and 4 (Scenario 2) | `results/abl_seed*.json` |
| Figures 1, 2, 3 (Scenario 1, seed 1) | `scatter_all_feats.PNG`, `CIs_all_feats.PNG`, `resisds_all_with_axes_new.PNG` in `figures/` |
| Figures 4, 5, 6 (Scenario 2, seed 1) | `scatter_ablations.PNG`, `CIs_ablations.PNG`, `resids_ablations_with_axes_new.PNG` in `figures/` |
| Settings of MEnKF-ANN (Section 4.2) | `menkf.PAPER` |
| Modifications of the base models (Section 4.1) | `base_models.py` |

## Details

| Page | What is in it |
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
