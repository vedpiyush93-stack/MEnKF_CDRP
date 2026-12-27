"""Reproduce the tables and figures of the paper with one command.

    python reproduce.py              # Tables 1 to 4 from the saved fits in results/                    (a second)
    python reproduce.py --refit      # refit MEnKF-ANN (10 seeds x 2 scenarios), redraw Figures 1 to 6,
                                     # and compare everything with the saved files                      (1 to 3 minutes)
    python reproduce.py --from-raw   # the same, starting from the raw files: data -> embeddings from the
                                     # saved DeepCDR and DualGCN weights -> fits -> tables and figures  (needs TensorFlow)

A rerun never overwrites a saved file: everything it produces goes to rerun/.
For other seeds, settings or embeddings, use new_run.py.
"""
import argparse, importlib.util, json, subprocess, sys
import numpy as np
import menkf

SEEDS = range(1, 11)
TOLERANCE = 1e-6               # a refit counts as equal to the saved fit below this difference; ours is 0
ROWS = ["RMSPE", "Coverage (%)", "Width", "ρ", "Weight of DeepCDR", "Weight of DualGCN"]
PRINTED = {   # Tables 1 to 4 as printed in the paper, in the order of ROWS
    "all": ["1.285 ± 0.008", "96.35 ± 0.72", "5.72 ± 0.39", "0.894 ± 0.002", "0.48 ± 0.17", "0.52 ± 0.17"],
    "abl": ["1.288 ± 0.008", "95.80 ± 0.66", "5.49 ± 0.23", "0.893 ± 0.001", "0.46 ± 0.14", "0.54 ± 0.14"]}


def tables(results="results", seeds=SEEDS, scenarios=None):
    """Tables 1 to 4, per scenario in the order of ROWS: mean ± sample standard deviation (n - 1) over the seeds (the
    10 seeds of the paper by default), rounded as in the paper. With a single seed, the value alone.
    The weight of a base model is the sum of the model-averaging weights of its two networks."""
    out = {}
    for sc in scenarios or menkf.SCENARIOS:
        fits = [json.load(open(f"{results}/{sc}_seed{s}.json"))["best"] for s in seeds]
        w = np.array([f["weights"] for f in fits])
        columns = [(np.array([f["rmse"] for f in fits]), 3), (100 * np.array([f["coverage"] for f in fits]), 2),
                   (np.array([f["width"] for f in fits]), 2), (np.array([f["pearson"] for f in fits]), 3),
                   (w[:, 0] + w[:, 1], 2), (w[:, 2] + w[:, 3], 2)]
        out[sc] = [f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v[0]:.{d}f}" for v, d in columns]
    return out


def difference(results, saved="results"):
    """Largest absolute difference between two sets of fits, over every test prediction and interval limit."""
    return max(float(np.abs(np.load(f"{results}/{sc}_seed{s}.npz")[k] - np.load(f"{saved}/{sc}_seed{s}.npz")[k]).max())
               for sc in menkf.SCENARIOS for s in SEEDS for k in ("pred", "lower", "upper"))


def py(*args):
    print("\n$ python " + " ".join(args), flush=True)
    if subprocess.call([sys.executable, *args]):
        sys.exit("failed: python " + " ".join(args))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")       # ± and ρ print everywhere, also into a file or a pipe on Windows
    p = argparse.ArgumentParser(description="Reproduce the tables and figures of the paper.")
    p.add_argument("--refit", action="store_true", help="refit the 20 MEnKF-ANN fits and redraw the figures")
    p.add_argument("--from-raw", action="store_true", help="first rebuild the data and the embeddings too (needs TensorFlow)")
    p.add_argument("--workers", type=int, default=None, help="fits run at the same time; each needs about 2.6 GB "
                                                             "(default: half the cores)")
    a = p.parse_args()
    arms, results = "embeddings/arms.npz", "results"
    if a.from_raw:
        if importlib.util.find_spec("tensorflow") is None:
            sys.exit("--from-raw needs TensorFlow: use the environment of requirements-base.txt (see the README)")
        py("prep.py")                                             # raw/ -> rerun/data/prep.npz
        for m in ("cdr", "gcn"):                                  # saved weights -> embeddings of the D_tar rows
            py("base_models.py", "--model", m, "--device", "cpu", "--data", "rerun/data/prep.npz",
               "--eval-weights", f"models/{m}_seed0.weights.h5", "--outdir", "rerun/check")
        arms = "rerun/embeddings/arms.npz"
        py("build_arms.py", "rerun/check", arms)
    if a.refit or a.from_raw:
        results = "rerun/results"
        print(f"\nrefitting MEnKF-ANN on {arms}: 10 seeds x 2 scenarios", flush=True)
        menkf.run_all(arms=arms, outdir=results, workers=a.workers)

    T = tables(results)
    print(f"\nTables 1 to 4: mean ± standard deviation over 10 seeds, 3,500 test rows ({results}/)\n")
    print(f"{'':<21}{'Scenario 1':<18}{'Scenario 2':<18}as in the paper")
    for i, row in enumerate(ROWS):
        same = all(T[sc][i] == PRINTED[sc][i] for sc in T)
        print(f"{row:<21}{T['all'][i]:<18}{T['abl'][i]:<18}{'yes' if same else 'NO'}")
    ok = T == PRINTED
    print("\nTables 1 to 4 equal the tables printed in the paper:", "yes" if ok else "NO")

    if a.refit or a.from_raw:
        import figures
        new = figures.make(results, "rerun/figures", seed=1)
        same = sum(open(x, "rb").read() == open(y, "rb").read() for x, y in zip(new, figures.paths("figures")))
        largest = difference(results)
        print(f"Refits against the saved fits (every test prediction and interval limit of the 20 fits):\n"
              f"    largest difference {largest:.1e}" + ("" if largest < TOLERANCE else f", above {TOLERANCE:.0e}: NO"))
        print(f"Figures 1 to 6 redrawn in rerun/figures: {same} of {len(new)} byte-identical to figures/")
        ok = ok and largest < TOLERANCE            # the figures are not counted: their bytes depend on the system
    sys.exit(0 if ok else 1)
