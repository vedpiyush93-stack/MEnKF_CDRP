# Data

[← README](../README.md) · [Method and settings](method.md) · [Reproducibility](reproducibility.md)

## The dataset

86,530 responses (log IC50 of a drug on a cell line), for 208 drugs and 525 cancer cell lines. This is the dataset
curated by the DualGCN authors. Per drug: a molecular graph with up to 100 atoms and 75 features per atom. Per cell line:
gene expression (691 genes), methylation (808 sites), mutation (34,673 positions) and CNV (691 genes).

| Set | Rows | Used for |
|---|---|---|
| D_dom, training (80 %) | 55,371 | training DeepCDR and DualGCN |
| D_dom, validation (20 %) | 13,843 | early stopping of DeepCDR and DualGCN, and choosing the epoch whose weights are kept |
| D_tar, training | 13,816 | fitting MEnKF-ANN |
| D_tar, test | 3,500 | testing MEnKF-ANN: every number reported in the paper |

D_dom has 69,214 rows and D_tar 17,316. The base models never see D_tar.

> [!NOTE]
> Two inputs are fixed and are not produced by any script or seed in this repository: the division of the 86,530 rows
> into D_dom and D_tar (`raw/D_dom_pairs.csv`, `raw/D_tar_pairs.csv`), and the order of the D_tar rows, which decides
> the 13,816 training and the 3,500 test rows (`perm` in `data/local_rows.npz`). Both were drawn once when the study
> began, and every rerun starts from them.

## Raw files (`raw/`, 28 MB)

The raw data were taken from the [DeepCDR](https://github.com/kimmo1019/DeepCDR) and
[DualGCN](https://github.com/horsedayday/DualGCN) repositories, which collected them from the GDSC, CCLE, PubChem and
STRING databases. We only changed the file formats. In `data/prep.npz` the feature tables are rounded to half
precision (16-bit floats); the saved base models were trained on these values. Please cite the two papers and these
databases when you use the data.

| File | Content | Taken from | Database |
|---|---|---|---|
| `drugs_cell_lines_ic50.csv` | log IC50 of every (drug, cell line) pair | DeepCDR | GDSC |
| `gdsc_drug_list.csv` | the drugs and their PubChem ids (unchanged file) | DeepCDR, DualGCN | GDSC |
| `drugs_smile_strings.csv` | SMILES string of every drug | DeepCDR | PubChem |
| `drug_gcn_features.pickle`, `drug_gcn_normalized_adj_mats.pickle` | molecular graph of every drug: 75 features per atom, and the normalized adjacency matrix | DeepCDR | computed from the SMILES strings |
| `omics_lookup_models.zip` | omics profiles of every cell line, stored as Keras look-up models: methylation and mutation; gene expression and CNV. `prep.py` unpacks it next to itself (139 MB) | DeepCDR; DualGCN | CCLE |
| `common_genes.pickle` | the 691 of DualGCN's 697 genes that are available in our data, used for expression and CNV | DualGCN | |
| `PPI_network.txt` | protein-protein interaction network of the genes (unchanged file) | DualGCN | STRING |
| `D_dom_pairs.csv`, `D_tar_pairs.csv` | which (cell line, drug) pairs are in D_dom and which in D_tar. `Cell_Line` is the DepMap id of the cell line, `Drug_ID` the PubChem id of the drug | this study | |

## Processed inputs (`data/`)

`data/prep.npz` (95 MB) holds every input of the base models. `prep.py` builds it from `raw/`.

| Array | Shape | Content |
|---|---|---|
| `drug_feat`, `drug_adj` | (208, 100, 75), (208, 100, 100) | atom features and adjacency matrix of each drug |
| `expr`, `methy`, `mut`, `cnv` | (525, 691), (525, 808), (525, 34673), (525, 691) | omics profiles of each cell line |
| `ppi` | (691, 691) | normalized gene-gene adjacency matrix of the 691 genes (DualGCN) |
| `drugs`, `cells` | 208, 525 | drug ids and cell-line ids |
| `train_d`, `train_c`, `train_y` | 55,371 | drug index, cell-line index and log IC50 of the D_dom training rows |
| `valid_d`, `valid_c`, `valid_y` | 13,843 | the same for the D_dom validation rows |
| `test_d`, `test_c`, `test_y` | 17,316 | the same for the D_tar rows |

`data/local_rows.npz` holds the order of the D_tar rows used in the paper (`perm`): the first 13,816 train MEnKF-ANN,
the last 3,500 are the test rows.

## Saved outputs

Every file a step produces is saved, so each step can be checked without running the one before it.

| File | Content |
|---|---|
| `models/<model>_seed0.weights.h5` | trained weights of DeepCDR (`cdr`) and DualGCN (`gcn`) |
| `models/<model>_seed0.json` | training record: settings, loss of every epoch, RMSE and Pearson correlation on each set |
| `models/<model>_seed0.pred_{train,valid,test}.npy` | predictions on the D_dom training, D_dom validation and D_tar rows |
| `models/<model>_seed0.emb_test.npz` | the 100-dimensional embeddings of the 17,316 D_tar rows: `drug`, each omics type, and the combined `omics` |
| `embeddings/arms.npz` | what MEnKF-ANN reads: `y` and the four arms of each scenario (`all_1` … `all_4`, `abl_1` … `abl_4`), each 17,316 × 100, in the row order of the paper |
| `results/<scenario>_seed<k>.json` | one MEnKF-ANN fit: `best` holds the reported metrics (`rmse` is the RMSPE of the paper, `pearson` is ρ, `coverage`, `width`, `weights`), the settings and the number of updates; `history` holds the same metrics after every update |
| `results/<scenario>_seed<k>.npz` | the 3,500 test rows of that fit: `pred`, `lower`, `upper`, the observed `y`, and their order `rows` |
| `results/<scenario>_seed1_ensemble.npy` | the fitted ensemble of seed 1: 3000 members × 3276 columns |
| `figures/*.PNG` | Figures 1 to 6 of the paper, 600 dpi, with the file names of the manuscript |

`<scenario>` is `all` (Scenario 1) or `abl` (Scenario 2).

## License of the data

The files in `raw/` and the arrays built from them in `data/` come from the DeepCDR and DualGCN repositories and from
GDSC, CCLE, PubChem and STRING. They remain under the terms of their sources.
