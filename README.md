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

[Results](#results) · [How it fits together](#how-it-fits-together) · [Reproduce the paper](#reproduce-the-paper) · [New runs](#new-runs) · [Details](#details)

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

## How it fits together

The work is a chain of five steps. Each step is one script, and everything a step writes is saved in this repository,
so the chain can be picked up at any step.

| Step | Script | Reads → writes | In the paper |
|---|---|---|---|
| **1 · Data** | [`prep.py`](prep.py) | `raw/` → `data/` | Sections 2 and 4.1: the data and its split |
| **2 · Base models** | [`base_models.py`](base_models.py) | `data/` → `models/` | Section 4.1: DeepCDR and DualGCN |
| **3 · Embeddings** | [`build_arms.py`](build_arms.py) | `models/` → `embeddings/` | Section 4.1: the four embeddings |
| **4 · MEnKF-ANN** | [`menkf.py`](menkf.py) | `embeddings/` → `results/` | Sections 3 and 4.2: the method and its settings |
| **5 · Tables and figures** | [`reproduce.py`](reproduce.py), [`figures.py`](figures.py) | `results/` → `figures/` | Tables 1 to 4, Figures 1 to 6 |

Three files run the chain for you:

| File | What it does | Use it to |
|---|---|---|
| [`reproduce.py`](reproduce.py) | checks the saved results against the paper; with `--refit` it runs steps 4 and 5 again and compares them with the saved files | [reproduce the paper](#reproduce-the-paper) |
| [`new_run.py`](new_run.py) | runs steps 4 and 5 with your own seeds, settings or embeddings | [make a new run](#new-runs) |
| [`MEnKF_CDRP.ipynb`](MEnKF_CDRP.ipynb) | goes through all five steps and shows every table and figure | read the work from start to end |

<details>
<summary><b>Where each table, figure and setting of the paper is</b></summary>

<br>

| In the paper | Here |
|---|---|
| Tables 1 and 2 (Scenario 1) | `results/all_seed*.json` |
| Tables 3 and 4 (Scenario 2) | `results/abl_seed*.json` |
| Figures 1, 2, 3 (Scenario 1, seed 1) | `scatter_all_feats.PNG`, `CIs_all_feats.PNG`, `resisds_all_with_axes_new.PNG` in `figures/` |
| Figures 4, 5, 6 (Scenario 2, seed 1) | `scatter_ablations.PNG`, `CIs_ablations.PNG`, `resids_ablations_with_axes_new.PNG` in `figures/` |
| Model averaging, Equation (7), and the update of the ensemble, Equation (11) | `menkf.py` ([which function is which](docs/method.md#from-the-paper-to-the-code)) |
| Settings of MEnKF-ANN (Section 4.2) | `menkf.PAPER` ([the list](docs/method.md#menkf-ann)) |
| Modifications of the base models (Section 4.1) | `base_models.py` ([what changed](docs/method.md#base-models)) |

In file names, `all` is Scenario 1 (all omics) and `abl` is Scenario 2 (methylation and CNV only).

</details>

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

| Run | Time | What it does |
|---|---|---|
| `python reproduce.py` | 1 second | Tables 1 to 4, checked against the paper |
| `python reproduce.py --refit` | 1 to 3 minutes | steps 4 and 5 again, compared with the saved files |
| `jupyter notebook MEnKF_CDRP.ipynb` | a few seconds | all five steps, with the paper's tables |

`python reproduce.py --refit` fits all 20 models and draws Figures 1 to 6 again. It ends like this:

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

**3. From the raw files** (optional, needs TensorFlow, 3 to 8 minutes)

```bash
python3.11 -m venv .venv-base && source .venv-base/bin/activate
pip install -r requirements-base.txt
python reproduce.py --from-raw
```

This runs the chain from step 1: it rebuilds the data from `raw/`, recomputes the embeddings from the saved DeepCDR
and DualGCN weights, refits MEnKF-ANN and redraws the figures, and compares each step with the saved files.

> [!NOTE]
> **How exact is exact?** On our machine, with `requirements.txt`, a refit equals the saved fits in every digit
> (difference 0). In the TensorFlow environment, which has an older numpy, the tables are the same and the predictions
> differ by at most 2.7e-12. On another computer the last digits can differ. The base models themselves are the one
> thing that cannot be retrained to the same numbers, so the saved weights are used.
> [Reproducibility](docs/reproducibility.md) has the full list of checks.

## New runs

`new_run.py` fits MEnKF-ANN again with your own choices (steps 4 and 5). It prints your results next to Tables 1 to 4
of the paper and draws the figures. Everything goes to `rerun/<name>/`, and the saved results are never touched.

```bash
# one more seed of Scenario 1                                  (30 seconds)
python new_run.py --scenario 1 --seeds 11

# both scenarios with 10 other seeds                           (1 to 3 minutes)
python new_run.py --seeds 11-20 --name seeds_11_20

# the 20 fits of the paper with another setting                (under a minute)
python new_run.py --ensemble-size 1000 --name N_1000
```

The third command shows what a setting does: with 1000 ensemble members instead of 3000 the intervals are narrower
and cover about 93 % of the test responses instead of about 96 %.

The second command ends like this, with your numbers in the columns `this run`:

```text
Results on the 3,500 test rows
  this run    mean ± standard deviation over seeds 11 to 20
  paper       Tables 1 to 4: mean ± standard deviation over seeds 1 to 10

                     Scenario 1                      Scenario 2
                     this run        paper           this run        paper
RMSPE                …               1.285 ± 0.008   …               1.288 ± 0.008
Coverage (%)         …               96.35 ± 0.72    …               95.80 ± 0.66
Width                …               5.72 ± 0.39     …               5.49 ± 0.23
ρ                    …               0.894 ± 0.002   …               0.893 ± 0.001
Weight of DeepCDR    …               0.48 ± 0.17     …               0.46 ± 0.14
Weight of DualGCN    …               0.52 ± 0.17     …               0.54 ± 0.14

Fits     rerun/seeds_11_20/          files all_*: Scenario 1, files abl_*: Scenario 2
Figures  rerun/seeds_11_20/figures/  drawn from seed 11, like the figures of the paper
```

**What you can change**

| Option | What it is | Value in the paper |
|---|---|---|
| `--scenario` | `1` or `2` | both |
| `--seeds` | one seed (`11`), a range (`11-20`) or a list (`1,5,9`) | 1 to 10 |
| `--ensemble-size` | $`N`$, the number of ensemble members | 3000 |
| `--sigma2-fudge` | $`\sigma^{2}_{\mathrm{fudge}}`$, the variance of the noise added after each update | 0.02 |
| `--sigma2-anns` | $`\sigma^{2}_{\mathrm{ANNs}}`$, the variance of the initial network weights | 0.1 |
| `--sigma2-avgweights` | $`\sigma^{2}_{\mathrm{AvgWeights}}`$, the variance of the initial model-averaging weights | 0.25 |
| `--sigma2-targetvar` | $`\sigma^{2}_{\mathrm{TargetVar}}`$, the variance of the initial response-variance state | 0.01 |
| `--batch-size` | rows per update | 2500 |
| `--patience` | stopping rule: updates without an improvement | 6 |
| `--min-delta` | stopping rule: the smallest improvement that counts | 0.01 (1 %) |
| `--max-epochs` | cap on the passes over the training rows (never reached) | 50 |

An option that is left out keeps the value of the paper. `--name` is the folder of the run, `rerun/<name>/`
(`rerun/new_run/` if left out). Give each run its own name: a second run with the same name replaces the fits of the
same scenario and seed and leaves the others. `python new_run.py -h` lists every option, and
[Method and settings](docs/method.md) explains each setting.

**What a run leaves in `rerun/<name>/`**

| File | What it holds |
|---|---|
| `all_seed11.json` | one fit: RMSPE, coverage, width, ρ, model-averaging weights, settings, and every update |
| `all_seed11.npz` | its predictions and interval limits for the test rows, the observed responses, and the order of the rows (`rows`) |
| `all_seed11_ensemble.npy` | the fitted ensemble, saved for the first seed of the run |
| `figures/` | the figures, drawn from the first seed like those of the paper |

Files that start with `all` are Scenario 1 and files that start with `abl` are Scenario 2, as in `results/`.

<details>
<summary><b>Retrain DeepCDR and DualGCN first</b> (the whole chain, about an hour on a GPU)</summary>

<br>

This needs the TensorFlow environment of [From the raw files](#reproduce-the-paper) above.

```bash
# step 1: the data, written to rerun/data/prep.npz
python prep.py

# step 2: the two base models, written to rerun/models
python base_models.py --model cdr --batch 1024 --lr 1e-3 --epochs 100 \
       --data rerun/data/prep.npz --outdir rerun/models
python base_models.py --model gcn --batch 4096 --lr 2e-3 --epochs 110 \
       --data rerun/data/prep.npz --outdir rerun/models

# step 3: their embeddings, written to rerun/embeddings/arms.npz
python build_arms.py rerun/models rerun/embeddings/arms.npz

# steps 4 and 5: the 20 fits, the tables and the figures, written to rerun/retrained
python new_run.py --embeddings rerun/embeddings/arms.npz --name retrained
```

A retrained base model does not land on the saved one, even with the same seed, because GPU arithmetic is not
bit-reproducible. The new tables will be close to the paper's, not equal
([why](docs/reproducibility.md#base-models)). The `RETRAIN_BASE` switch of the notebook runs steps 2 to 5 of
this chain.

</details>

<details>
<summary><b>Combine your own models</b></summary>

<br>

MEnKF-ANN reads one file with the response of every row and four embeddings of every row, one per network. Each
embedding has 100 columns.

```python
import numpy as np

# y: the n responses.  E1 to E4: four arrays of n rows and 100 columns
np.savez("my_embeddings.npz", y=y, mine_1=E1, mine_2=E2, mine_3=E3, mine_4=E4)
```

```bash
# fit on the first 4000 rows of the file, test on the rest
python new_run.py --embeddings my_embeddings.npz --train-rows 4000 --name mine
```

The four arrays are named `<name>_1` to `<name>_4`. Here the name is `mine`, and the files of the run start with it.
Arrays 1 and 2 are the embeddings of one model and arrays 3 and 4 those of the other; the run reports the weight of
each pair. The code is written for four networks and embeddings of 100 columns.

</details>

## Use a saved fit

A fitted ensemble turns the four embeddings of any rows into predictions with 95 % prediction intervals.

```python
import numpy as np, menkf

# the fitted ensemble of Scenario 1, seed 1: 3000 members
ens = np.load("results/all_seed1_ensemble.npy")
X_train, y_train, X_test, y_test = menkf.load("embeddings/arms.npz", "all")

# prediction and interval limits of every test row
pred, lower, upper = menkf.predict(ens, X_test)
```

The saved fit `results/all_seed1.npz` holds the same test rows in the shuffled order `rows`, so `pred[rows]` equals its
`pred`. `new_run.py` saves the same kind of files for the first seed of every run.

## Details

| Page | What is in it |
|---|---|
| [**Method and settings**](docs/method.md) | every setting of MEnKF-ANN, where each part of the method is in the code, the four arms, how the base models differ from the originals |
| [**Data**](docs/data.md) | the dataset and its split, where each raw file comes from, what every saved file holds |
| [**Reproducibility**](docs/reproducibility.md) | what we checked and found, the two environments, the machine, time and memory |

## Credits and license

The base models and the data come from their authors' public repositories. Please cite them when you use this code.

| | Paper | Repository |
|---|---|---|
| DeepCDR | Liu, Hu, Jiang and Zhou. *Bioinformatics* 36, i911–i918, 2020 | [kimmo1019/DeepCDR](https://github.com/kimmo1019/DeepCDR) |
| DualGCN | Ma, Liu, Li, Zhou, Jiang and Zhang. *BMC Bioinformatics* 23, 1–13, 2022 | [horsedayday/DualGCN](https://github.com/horsedayday/DualGCN) |

The code is released under the [MIT License](LICENSE). The files in `raw/` and `data/` remain under the terms of their
sources ([Data](docs/data.md#license-of-the-data)).

Questions: please open an issue.
