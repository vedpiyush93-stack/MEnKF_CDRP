"""Step 3 of 5. Put the base-model embeddings of the 17,316 D_tar rows into the form MEnKF-ANN reads.

    python build_arms.py [folder with the *.emb_test.npz files] [output file]
                                                       # defaults: models, rerun/embeddings/arms.npz

    all_1..4 (Scenario 1):  DeepCDR drug | DeepCDR combined multi-omics | DualGCN drug | DualGCN combined multi-omics
    abl_1..4 (Scenario 2):  DeepCDR drug | DeepCDR methylation          | DualGCN drug | DualGCN CNV

The *.emb_test.npz files are written by base_models.py, both when it trains a model and when it loads saved weights
(--eval-weights). Those of the saved models are in models/. Every embedding is 100-dimensional, so nothing is reduced
or rescaled. Rows are put in the order used in the paper (data/local_rows.npz): the first 13,816 are the MEnKF-ANN
training rows, the last 3,500 the test rows. The result is compared with the saved embeddings/arms.npz.
"""
import os, sys
import numpy as np

SAVED = "embeddings/arms.npz"


def build(src="models"):
    """The response and the eight arms (four per scenario) of the D_tar rows, from the embeddings in the folder src."""
    L = np.load("data/local_rows.npz")
    perm, y = L["perm"], L["y"]
    C, G = np.load(f"{src}/cdr_seed0.emb_test.npz"), np.load(f"{src}/gcn_seed0.emb_test.npz")
    for Z in (C, G):       # the reordering must reproduce the response, the drug and the cell line of every row
        assert np.allclose(Z["y"][perm], y) and np.array_equal(Z["drug_index"][perm], L["drug_index"]) \
            and np.array_equal(Z["cell_index"][perm], L["cell_index"])
    arms = dict(all_1=C["drug"], all_2=C["omics"], all_3=G["drug"], all_4=G["omics"],
                abl_1=C["drug"], abl_2=C["methy"], abl_3=G["drug"], abl_4=G["cnv"])
    return dict(y=y, **{k: v[perm].astype("float32") for k, v in arms.items()})


def same_as_saved(arms, saved=SAVED):
    """True if every array equals the one in the saved file."""
    S = np.load(saved)
    return sorted(S.files) == sorted(arms) and all(np.array_equal(S[k], arms[k]) for k in S.files)


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "models"
    dst = sys.argv[2] if len(sys.argv) > 2 else "rerun/embeddings/arms.npz"
    arms = build(src)
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    np.savez(dst, **arms)
    print(f"saved {dst}: {len(arms['y'])} rows, " + ", ".join(f"{k} {v.shape[1]}-d" for k, v in arms.items() if k != "y"))
    print(f"every array equal to the one in {SAVED}:", same_as_saved(arms))
