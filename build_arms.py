"""Put the base-model embeddings of the 17,316 D_tar rows into the form MEnKF-ANN reads.

    python build_arms.py [folder with the *.emb_test.npz files] [output file]      # defaults: models, embeddings/arms.npz

    all_1..4 (Scenario 1):  DeepCDR drug | DeepCDR combined multi-omics | DualGCN drug | DualGCN combined multi-omics
    abl_1..4 (Scenario 2):  DeepCDR drug | DeepCDR methylation          | DualGCN drug | DualGCN CNV

Every embedding is 100-dimensional, so nothing is reduced or rescaled. Rows are put in the order used in the paper
(data/local_rows.npz): the first 13,816 are the MEnKF-ANN training rows, the last 3,500 the test rows.
"""
import os, sys
import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "models"
dst = sys.argv[2] if len(sys.argv) > 2 else "embeddings/arms.npz"
L = np.load("data/local_rows.npz")
perm, y = L["perm"], L["y"]
C, G = np.load(f"{src}/cdr_seed0.emb_test.npz"), np.load(f"{src}/gcn_seed0.emb_test.npz")
for Z in (C, G):       # the reordering must reproduce the response, the drug and the cell line of every row
    assert np.allclose(Z["y"][perm], y) and np.array_equal(Z["drug_index"][perm], L["drug_index"]) \
        and np.array_equal(Z["cell_index"][perm], L["cell_index"])
arms = dict(all_1=C["drug"], all_2=C["omics"], all_3=G["drug"], all_4=G["omics"],
            abl_1=C["drug"], abl_2=C["methy"], abl_3=G["drug"], abl_4=G["cnv"])
os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
np.savez(dst, y=y, **{k: v[perm].astype("float32") for k, v in arms.items()})
print(f"saved {dst}: {len(y)} rows, " + ", ".join(f"{k} {v.shape[1]}-d" for k, v in arms.items()))
