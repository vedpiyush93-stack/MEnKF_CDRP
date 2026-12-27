# Reproducibility

[← README](../README.md) · [Method and settings](method.md) · [Data](data.md)

Every random number is drawn from a seed, and every file a step produces is saved. This page lists what we checked,
what we found, and the environments we used.

## What we checked

| Check | Result |
|---|---|
| MEnKF-ANN refitted on the same machine, same environment | ✅ identical: every prediction and interval limit of all 20 fits (difference 0) |
| MEnKF-ANN refitted in a new environment built from `requirements.txt` | ✅ identical (difference 0) |
| Figures 1 to 6 redrawn from the saved fits | ✅ byte-identical to the saved files |
| Saved base-model weights loaded again, embeddings recomputed | ✅ identical to `embeddings/arms.npz` (difference 0) |
| `data/prep.npz` rebuilt from `raw/` | ✅ identical |
| MEnKF-ANN refitted in the base-model environment (numpy 1.26.4 instead of 2.5.2) | ✅ same tables; every fit stops at the same update; predictions and interval limits differ by at most 2.7e-12 |
| Notebook run in a new environment built from `requirements-base.txt`, with `RERUN_MENKF` and `CHECK_BASE` on | ✅ runs without error |
| `python reproduce.py --from-raw` in the base-model environment: data, embeddings, fits, tables, figures | ✅ data and embeddings identical; tables equal the paper; predictions differ by at most 2.7e-12; figures byte-identical |
| Division into D_dom and D_tar, and the order of the D_tar rows | given as files (`raw/D_*_pairs.csv`, `data/local_rows.npz`); they cannot be drawn again |
| Base models retrained with the same seed on the GPU | ⚠️ **not identical**, see below |

## Base models

> [!WARNING]
> A retrained base model does not land on the saved one, even with the same seed. **For exact reproduction, use the
> saved weights in `models/`.** This is what `reproduce.py` and the notebook do. Every number in the paper is computed
> from them, and they reproduce exactly.

The models are trained on the GPU, and GPU arithmetic is not bit-reproducible: sums are accumulated in a different
order from run to run, the differences are tiny at first and grow during training. In a short test, two runs on the CPU
(`--device cpu`) with the same seed gave identical weights, and two runs on the GPU did not. CPU training is slower and
was not used for the paper.

A retrained model gives slightly different embeddings, and so the MEnKF-ANN results can change slightly. We retrained
DeepCDR with the same seed on the same machine and stopped after 72 of the 100 epochs; it followed the saved run
closely but not exactly:

| Epoch | Saved model: validation RMSE | Retrained model: validation RMSE |
|---|---|---|
| 1 | 3.3318 | 3.3263 |
| 30 | 1.3502 | 1.3846 |
| 60 | 1.2049 | 1.2290 |

## Other machines

We ran everything on the machine below only. On another computer, operating system, numpy version or linear-algebra
library, the MEnKF-ANN results can differ in the last digits, because floating-point sums are rounded differently. The
differences between seeds (the ± in the tables) are far larger than this.

## Environments

Two environments were used. The exact versions are pinned in the two requirement files. `environment/` lists every
package of the MEnKF-ANN environment and of the environment in which the base models were trained; the five packages
of `requirements-base.txt` that only draw the figures and run the notebook were added to it later and are not in that
list.

| | Used for | Python | Main packages |
|---|---|---|---|
| `requirements.txt` | MEnKF-ANN, tables, figures, notebook | 3.13.0 | numpy 2.5.2, scipy 1.18.1, matplotlib 3.11.1 |
| `requirements-base.txt` | DeepCDR and DualGCN (it also runs everything else) | 3.11.15 | tensorflow 2.15.1, tensorflow-metal 1.1.0, keras 2.15.0, numpy 1.26.4, scipy 1.17.1 |

```bash
# everything, including the base models
python3.11 -m venv .venv-base && source .venv-base/bin/activate
pip install -r requirements-base.txt
```

`tensorflow-metal` is the Apple GPU backend and is installed on Apple-silicon Macs only. On other machines TensorFlow
uses its own CPU or GPU backend; add `--device cpu` to the `base_models.py` commands to force the CPU. On Windows the
environment is activated with `.venv-base\Scripts\activate`. We ran everything on macOS only.

## Machine, time and memory

| Item | What we used and measured |
|---|---|
| Computer | MacBook Pro (Mac16,5), Apple M4 Max: 16 CPU cores (12 performance, 4 efficiency), 40-core GPU, 128 GB |
| System | macOS 27.2.1 |
| Base models | trained on the GPU (tensorflow-metal): 18 minutes for DeepCDR, 32 for DualGCN |
| MEnKF-ANN | CPU, numpy with Apple's Accelerate library: 20 seconds and about 2.6 GB of memory per fit |
| All 20 fits | 1 to 3 minutes in 8 processes (about 21 GB); 5 minutes with the numpy of `requirements-base.txt` |
| Disk | about 670 MB for the clone (260 MB to download), about 450 MB for the Python environment, 1.6 GB for the base-model environment |

The 20 fits run in parallel, in half as many processes as the computer has cores. With less memory, run fewer at a
time: `python reproduce.py --refit --workers 2` needs about 5 GB. The results do not depend on the number of processes.
