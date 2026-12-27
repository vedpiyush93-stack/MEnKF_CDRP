"""Step 1 of 5. Build the inputs of the base models from the raw files in raw/ (how data/prep.npz was made).

    python prep.py [output file]        # default rerun/data/prep.npz; the result is compared with data/prep.npz

1. the GDSC responses are merged with the drugs' SMILES strings. An 80/20 split (seed 42) is drawn and put back
   together, which only fixes the order of the rows;
2. the (cell line, drug) pairs of D_dom and D_tar are picked out, as listed in raw/D_dom_pairs.csv and
   raw/D_tar_pairs.csv; D_dom is split 80/20 (seed 42) into the rows that train the base models and the rows that
   stop their training;
3. the features are stored once per drug (molecular graph) and once per cell line (four omics profiles), with index
   arrays that say which drug and cell line each row has;
4. for DualGCN, the normalised gene-gene (STRING) adjacency matrix of the 691 genes is stored (ppi).
Needs TensorFlow: the omics profiles of the cell lines are stored in raw/omics_lookup_models.zip as Keras look-up models.
"""
import os, pickle, sys, time, zipfile
import numpy as np, pandas as pd, scipy.sparse as sp
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from sklearn.model_selection import train_test_split

tf.config.set_visible_devices([], "GPU")          # lookups only; keep the GPU free
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "rerun", "data", "prep.npz")
D, M = HERE + "/raw/", HERE + "/raw/omics_lookup_models/"
if not os.path.isdir(M):
    zipfile.ZipFile(D + "omics_lookup_models.zip").extractall(M)
t0 = time.time()

ic50 = pd.read_csv(D + "drugs_cell_lines_ic50.csv")
smiles = pd.read_csv(D + "drugs_smile_strings.csv")
df = pd.merge(ic50, smiles, on="drug_id")[["drug_id", "Cancer_Cell_Line", "Smiles", "IC50"]]
df["drug_id"] = df["drug_id"].astype(object)
print("merged", df.shape)                           # (186789, 4)

gtr = pd.read_csv(D + "D_dom_pairs.csv", usecols=["Cell_Line", "Drug_ID"])
gte = pd.read_csv(D + "D_tar_pairs.csv", usecols=["Cell_Line", "Drug_ID"])
p2d = pd.read_csv(D + "gdsc_drug_list.csv")[["drug_id", "PubCHEM"]]
p2d["PubCHEM"] = [v if str(v).isdigit() else np.nan for v in p2d["PubCHEM"]]
p2d = p2d.dropna()
p2d["drug_id"] = p2d["drug_id"].astype(str)
p2d["PubCHEM"] = p2d["PubCHEM"].astype(str)
print("pubchem map", p2d.shape)                     # (238, 2)

x_tr, x_va, y_tr, y_va = train_test_split(df.drop(["IC50"], axis=1), df["IC50"].values,
                                          test_size=0.20, random_state=42)
gtr["Drug_ID"] = gtr["Drug_ID"].astype(str); gte["Drug_ID"] = gte["Drug_ID"].astype(str)
gtr = p2d.merge(gtr, left_on=["PubCHEM"], right_on=["Drug_ID"])[["Cell_Line", "drug_id"]]
gte = p2d.merge(gte, left_on=["PubCHEM"], right_on=["Drug_ID"])[["Cell_Line", "drug_id"]]
x_tr = x_tr.copy(); x_va = x_va.copy()
x_tr["drug_id"] = x_tr["drug_id"].astype(str); x_va["drug_id"] = x_va["drug_id"].astype(str)
feats = pd.concat([x_tr, x_va], ignore_index=True)
ys = pd.concat([pd.DataFrame(y_tr.reshape(-1, 1)), pd.DataFrame(y_va.reshape(-1, 1))], ignore_index=True)
combo = pd.concat([feats, ys], axis=1)
combo.columns = ["drug_id", "Cancer_Cell_Line", "Smiles", "IC50"]
x_y_train = combo.merge(gtr, left_on=["Cancer_Cell_Line", "drug_id"], right_on=["Cell_Line", "drug_id"])
x_y_test = combo.merge(gte, left_on=["Cancer_Cell_Line", "drug_id"], right_on=["Cell_Line", "drug_id"])
print("D_dom", x_y_train.shape, "D_tar", x_y_test.shape)     # (69214, 5) (17316, 5)

x_train, x_valid, y_train, y_valid = train_test_split(x_y_train.drop(["IC50", "Cell_Line"], axis=1),
                                                      x_y_train["IC50"].values, random_state=42, test_size=0.2)
x_test, y_test = x_y_test.drop(["IC50", "Cell_Line"], axis=1), x_y_test["IC50"].values

ref = dict(train=(2.0558525880515073, 2.8441288895772825), valid=(2.0230610204435453, 2.835856668835907),
           test=(2.063824293081543, 2.8309603843576316))
for nm, y in (("train", y_train), ("valid", y_valid), ("test", y_test)):
    print(f"{nm:5s} n={len(y):6d} mean={np.mean(y)!r} sd={np.std(y)!r}  expected={ref[nm]}  "
          f"match={np.isclose(np.mean(y), ref[nm][0], atol=1e-12) and np.isclose(np.std(y), ref[nm][1], atol=1e-12)}")

drugs = sorted(set(x_train.drug_id) | set(x_valid.drug_id) | set(x_test.drug_id))
cells = sorted(set(x_train.Cancer_Cell_Line) | set(x_valid.Cancer_Cell_Line) | set(x_test.Cancer_Cell_Line))
dix = {d: i for i, d in enumerate(drugs)}; cix = {c: i for i, c in enumerate(cells)}
print("unique drugs", len(drugs), "cell lines", len(cells))

with open(D + "drug_gcn_features.pickle", "rb") as f: dfeat = pickle.load(f)
with open(D + "drug_gcn_normalized_adj_mats.pickle", "rb") as f: dadj = pickle.load(f)
drug_feat = np.stack([np.asarray(dfeat[d]) for d in drugs]).astype("float16").astype("float32")   # rounded to float16 precision,
drug_adj = np.stack([np.asarray(dadj[d]) for d in drugs]).astype("float16").astype("float32")     # as are the omics tables
                                                                # below: the saved models were trained on these values

def lookup(name, keys):
    m = tf.keras.models.load_model(M + name, compile=False)
    return m.predict(np.array(keys, dtype=object), batch_size=64, verbose=0)

cell_keys = np.array(cells, dtype=object)
expr = lookup("cancer_cell_gen_expr_model_no_norm_common", cell_keys).astype("float16").astype("float32")
methy = lookup("cancer_cell_gen_methy_model_no_norm", cell_keys).astype("float16").astype("float32")
cnv = lookup("cancer_copy_number_model_no_norm_common", cell_keys).astype("float16").astype("float32")
mut = lookup("cancer_cell_gen_mut_model_no_norm", cell_keys).astype("float16").astype("float32")
print("tables", drug_feat.shape, drug_adj.shape, expr.shape, methy.shape, cnv.shape, mut.shape)
for nm, a in (("expr", expr), ("methy", methy), ("cnv", cnv), ("mut", mut), ("drug_feat", drug_feat), ("drug_adj", drug_adj)):
    print(f"  {nm:9s} min={a.min():9.3f} max={a.max():9.3f} mean={a.mean():8.4f} sd={a.std():8.4f} "
          f"nan={int(np.isnan(a).sum())} frac_nonzero={np.mean(a != 0):.4f} unique_rows={len(np.unique(a.reshape(len(a), -1), axis=0))}")

# gene-gene (STRING) adjacency for the DualGCN cell-line branches
with open(D + "common_genes.pickle", "rb") as f: genes = pickle.load(f)
gi = {g: i for i, g in enumerate(genes)}
A = np.zeros((len(genes), len(genes)), dtype="float32")
for line in open(D + "PPI_network.txt"):
    g1, g2 = line.split("\t")[0], line.split("\t")[1]
    if g1 in gi and g2 in gi and gi[g1] <= gi[g2]:
        A[gi[g1], gi[g2]] = 1; A[gi[g2], gi[g1]] = 1
assert np.allclose(A, A.T)
A = A + np.eye(len(genes))
d = sp.diags(np.power(np.array(A.sum(1)), -0.5).flatten(), 0).toarray()
ppi = A.dot(d).transpose().dot(d).astype("float32")
print("ppi", ppi.shape, "symmetric", bool(np.allclose(ppi, ppi.T)), "edges", int((A.sum() - len(genes)) / 2), "ppi[0,:3]", ppi[0, :3])

def idx(x):
    return (np.array([dix[v] for v in x.drug_id], dtype="int32"),
            np.array([cix[v] for v in x.Cancer_Cell_Line], dtype="int32"))
out = dict(drug_feat=drug_feat, drug_adj=drug_adj, expr=expr, methy=methy, cnv=cnv, mut=mut,
           ppi=ppi, drugs=np.array(drugs), cells=np.array(cells))
for nm, x, y in (("train", x_train, y_train), ("valid", x_valid, y_valid), ("test", x_test, y_test)):
    out[nm + "_d"], out[nm + "_c"] = idx(x); out[nm + "_y"] = np.asarray(y, dtype="float64")
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
np.savez(OUT, **out)
print("saved", OUT, "in", round(time.time() - t0, 1), "s")
saved = np.load(os.path.join(HERE, "data", "prep.npz"))
same = sorted(saved.files) == sorted(out) and all(np.array_equal(saved[k], out[k]) for k in saved.files)
print("every array equal to the one in data/prep.npz:", same)
