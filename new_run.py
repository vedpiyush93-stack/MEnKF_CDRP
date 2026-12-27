"""A new run of MEnKF-ANN with your own seeds, settings or embeddings (steps 4 and 5 of the five).

    python new_run.py --scenario 1 --seeds 11                  # one more seed of Scenario 1
    python new_run.py --seeds 11-20 --name seeds_11_20         # both scenarios with 10 other seeds
    python new_run.py --ensemble-size 1000 --name N_1000       # the 20 fits of the paper with another setting
    python new_run.py -h                                       # every option

It fits MEnKF-ANN, prints the results next to Tables 1 to 4 of the paper and draws the figures.
Everything is written to rerun/<name>/. The saved results of the paper are never touched.
"""
import argparse, os, sys
import numpy as np
import menkf, reproduce

OPTIONS = {   # option of this script: (its name in menkf.PAPER, what it is, with the symbol of the paper)
    "ensemble-size": ("size_ens", "N of the paper: ensemble size"),
    "batch-size": ("batch_size", "rows per update"),
    "sigma2-fudge": ("fudging_var", "sigma^2_fudge of the paper: variance of the noise added after each update"),
    "sigma2-anns": ("var_weights", "sigma^2_ANNs of the paper: variance of the initial network weights"),
    "sigma2-avgweights": ("var_weight_weights",
                          "sigma^2_AvgWeights of the paper: variance of the initial model-averaging weights"),
    "sigma2-targetvar": ("var_D", "sigma^2_TargetVar of the paper: variance of the initial response-variance state"),
    "patience": ("patience", "stopping rule: stop after this many successive updates without an improvement"),
    "min-delta": ("min_delta", "stopping rule: an improvement lowers the training RMSE by at least this share"),
    "max-epochs": ("max_epochs", "cap on the number of passes through the training rows"),
}
assert {key for key, _ in OPTIONS.values()} == set(menkf.PAPER)
SAVED_ARMS = "embeddings/arms.npz"


def seed_list(text):
    """'11' -> [11];  '11-20' -> [11, ..., 20];  '1,5,9' -> [1, 5, 9]. A seed that is named twice is used once."""
    seeds = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        first, last = int(first), int(last or first)
        if last < first:
            raise ValueError(part)
        seeds += range(first, last + 1)
    return list(dict.fromkeys(seeds))


def span(seeds):
    """[11] -> 'seed 11';  [11, ..., 20] -> 'seeds 11 to 20';  [1, 5, 9] -> 'seeds 1, 5, 9'"""
    if len(seeds) == 1:
        return f"seed {seeds[0]}"
    if seeds == list(range(seeds[0], seeds[-1] + 1)):
        return f"seeds {seeds[0]} to {seeds[-1]}"
    return "seeds " + ", ".join(map(str, seeds))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")       # ± and ρ print everywhere, also into a file or a pipe on Windows
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                usage="python new_run.py [options]")
    p.add_argument("--scenario", default=None, metavar="1|2", help="Scenario 1 or 2 of the paper (default: both)")
    p.add_argument("--seeds", type=seed_list, default=list(reproduce.SEEDS), metavar="1-10",
                   help="one seed (11), a range (11-20) or a list (1,5,9); default: the 10 seeds of the paper")
    p.add_argument("--name", default="new_run", help="the run is written to rerun/<name>/ (default: new_run)")
    p.add_argument("--workers", type=int, default=None, metavar="K",
                   help="fits run at the same time; each needs about 2.6 GB (default: half the cores)")
    g = p.add_argument_group("settings of MEnKF-ANN (the value shown is the paper's, and the default)")
    for option, (key, what) in OPTIONS.items():
        g.add_argument("--" + option, dest=key, type=type(menkf.PAPER[key]), default=None,
                       metavar=str(menkf.PAPER[key]), help=what)
    o = p.add_argument_group("other embeddings (retrained base models, or your own models)")
    o.add_argument("--embeddings", dest="arms", default=SAVED_ARMS, metavar="FILE",
                   help="file with the response y and four embeddings of every row, named <name>_1 to <name>_4 "
                        f"(default: {SAVED_ARMS})")
    o.add_argument("--train-rows", type=int, default=None, metavar="N",
                   help="fit on the first N rows of the file and test on the rest (default: the rows of the paper)")
    a = p.parse_args()

    if a.name in ("", ".", "..") or a.name != os.path.basename(a.name) or "\\" in a.name:
        sys.exit("--name is the name of a folder inside rerun/, without slashes")
    if a.workers is not None and a.workers < 1:
        sys.exit("--workers must be at least 1")
    for option, (key, _) in OPTIONS.items():
        value, whole = getattr(a, key), isinstance(menkf.PAPER[key], int)
        least = 2 if key == "size_ens" else 1
        if value is not None and not (value >= least if whole else 0 <= value < float("inf")):
            sys.exit(f"--{option} must be " + (f"a whole number, at least {least}" if whole else "a number, zero or larger"))
    if not os.path.exists(a.arms):
        sys.exit(f"{a.arms} does not exist")
    try:
        file = np.load(a.arms)
        held = file.files
    except Exception:
        sys.exit(f"{a.arms} is not a file written by numpy.savez")
    # the sets of four embeddings in the file: "all" and "abl" in the saved one, your own name in yours
    sets = [n[:-2] for n in held if n.endswith("_1") and all(f"{n[:-2]}_{k}" in held for k in (2, 3, 4))]
    if "y" not in held or not sets:
        sys.exit(f"{a.arms} needs an array y and four arrays <name>_1 to <name>_4. It holds: {', '.join(held)}")
    scenarios = sets if a.scenario is None else [{"1": "all", "2": "abl"}.get(a.scenario, a.scenario)]
    if not set(scenarios) <= set(sets):
        sys.exit("--scenario is 1 or 2" if set(sets) == set(menkf.SCENARIOS) else
                 f"--scenario {a.scenario} is not in {a.arms}, which holds: {', '.join(sets)}")
    n_rows = len(file["y"])
    if file["y"].ndim != 1 or not np.isfinite(file["y"]).all():
        sys.exit(f"y in {a.arms} must be a one-dimensional array of numbers, without missing values")
    if a.train_rows is None and n_rows != menkf.TEST.stop:
        sys.exit(f"{a.arms} has {n_rows:,} rows. Say how many to fit on with --train-rows N; the rest are the test rows")
    if a.train_rows is not None and not 0 < a.train_rows < n_rows:
        sys.exit(f"--train-rows must be between 1 and {n_rows - 1:,}, the number of rows of {a.arms} minus one")
    for name in (f"{sc}_{k}" for sc in scenarios for k in (1, 2, 3, 4)):
        if file[name].shape != (n_rows, menkf.DIM):
            sys.exit(f"{name} in {a.arms} has shape {file[name].shape}. Every embedding needs one row per entry of y "
                     f"and {menkf.DIM} columns: ({n_rows}, {menkf.DIM})")
    changed = {key: getattr(a, key) for key, _ in OPTIONS.values() if getattr(a, key) not in (None, menkf.PAPER[key])}
    option_of = {key: option for option, (key, _) in OPTIONS.items()}
    out = f"rerun/{a.name}"

    print(f"New run, written to {out}/")
    n_fits = len(scenarios) * len(a.seeds)
    print(f"  fits        {' and '.join(menkf.label(sc) for sc in scenarios)}, {span(a.seeds)}: "
          f"{n_fits} fit{'s' if n_fits > 1 else ''}")
    print("  settings    " + ("; ".join(f"{option_of[k]} = {v} (paper: {menkf.PAPER[k]})" for k, v in changed.items())
                              + "; the rest as in the paper" if changed else "as in the paper"))
    if a.arms != SAVED_ARMS or a.train_rows:
        print(f"  embeddings  {a.arms}" + (f", first {a.train_rows:,} rows to fit, the rest to test" if a.train_rows else ""))
    if os.path.isdir(out) and any(name.endswith(".json") for name in os.listdir(out)):
        print(f"  note        {out}/ already holds fits: those of the same scenario and seed are replaced, the others stay")
    print(flush=True)
    menkf.run_all(arms=a.arms, outdir=out, scenarios=scenarios, seeds=a.seeds, workers=a.workers,
                  n_train=a.train_rows, **changed)

    T = reproduce.tables(out, a.seeds, scenarios)
    n_test = len(np.load(f"{out}/{scenarios[0]}_seed{a.seeds[0]}.npz")["y"])
    columns = []                                   # (scenario, heading, six values)
    for sc in scenarios:
        columns.append((sc, "this run", T[sc]))
        if sc in reproduce.PRINTED:
            columns.append((sc, "paper", reproduce.PRINTED[sc]))
    print(f"\nResults on the {n_test:,} test rows")
    print("  this run    " + (f"mean ± standard deviation over {span(a.seeds)}" if len(a.seeds) > 1 else span(a.seeds)))
    if any(h == "paper" for _, h, _ in columns):
        print("  paper       Tables 1 to 4: mean ± standard deviation over seeds 1 to 10")
    print("\n" + " " * 21 + "".join(f"{menkf.label(sc) if h == 'this run' else '':<16}" for sc, h, _ in columns).rstrip())
    print(" " * 21 + "".join(f"{h:<16}" for _, h, _ in columns).rstrip())
    rows = reproduce.ROWS if set(scenarios) <= set(menkf.SCENARIOS) else \
        reproduce.ROWS[:4] + ["Weight of 1 and 2", "Weight of 3 and 4"]       # the first and the second pair of embeddings
    for i, row in enumerate(rows):
        print(f"{row:<21}" + "".join(f"{values[i]:<16}" for _, _, values in columns).rstrip())

    import figures
    figures.make(out, f"{out}/figures", a.seeds[0], scenarios)
    paper_names = set(scenarios) <= set(menkf.SCENARIOS)
    print(f"\n{'Fits':<9}{out + '/':<{len(out) + 11}}" + (", ".join(f"files {sc}_*: {menkf.label(sc)}" for sc in scenarios) if paper_names
                                                           else "one .json and one .npz per fit"))
    print(f"{'Figures':<9}{out + '/figures/':<{len(out) + 11}}drawn from {span(a.seeds[:1])}, like the figures of the paper")
