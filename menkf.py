"""Step 4 of 5. MEnKF-ANN: a matrix ensemble Kalman filter that fits four small neural networks and their model-averaging
weights together, and returns a predictive distribution (hence a prediction interval) for every response.

Each of the four arms is a 100-8-1 perceptron (817 parameters) that reads one 100-dimensional embedding.
One ensemble member holds [arm 1 | arm 2 | arm 3 | arm 4 | 4 weight logits | variance state]: 3276 numbers
(d = 3273 in the paper; the code carries three unused columns behind the variance state. They start at zero, receive
the same noise as every other column after each update and are never read. They are kept because they take part in
the random draws: without them the same seed would give other numbers than the saved fits).
The prediction of a member is  sum_k s_k f_k(x)  with s = softmax(logits).

Everything random is drawn from the seed, so a fit is reproduced by running it again.

This file is the method. To run it:   python reproduce.py --refit   the 20 fits of the paper, checked against the saved ones
                                       python new_run.py             other seeds, settings or embeddings
"""
import json, multiprocessing, os, random, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.stats import pearsonr

PAPER = dict(                  # the settings used in the paper (Section 4.2)
    size_ens=3000,             # N: ensemble size
    batch_size=2500,           # m_t: rows per update, six batches per pass over the training rows
    var_weights=0.1,           # sigma^2_ANNs: variance of the initial network weights
    var_weight_weights=0.25,   # sigma^2_AvgWeights: variance of the initial model-averaging logits
    var_D=0.01,                # sigma^2_TargetVar: variance of the initial response-variance state
    fudging_var=0.02,          # sigma^2_fudge: variance of the noise added to the ensemble after each update
    patience=6,                # stop after this many successive updates (as many as one pass) ...
    min_delta=0.01,            # ... without the training RMSE falling at least 1 % below its reference value
    max_epochs=50)             # safety cap; the fits stop after 11 to 20 updates
TRAIN, TEST = slice(0, 13816), slice(13816, 17316)   # rows of D_tar used to fit MEnKF-ANN and to test it
# the two scenarios of the paper; "all" and "abl" are their names in the saved files (all_seed1.json, abl_seed1.json)
SCENARIOS = {"all": "Scenario 1 (all omics)", "abl": "Scenario 2 (methylation and CNV only)"}
HID, DIM = 8, 100
ANN = DIM * HID + HID + HID + 1    # 817 parameters per arm
STATE = 4 * ANN + 4 + 4            # 3276


def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def arm(X, ens):
    """Outputs of one arm for every ensemble member: X (m, 100), ens (N, 817) -> (N, m).
    The hidden layer is linear, so the two layers collapse into one matrix product."""
    n = ens.shape[0]
    W1 = ens[:, :DIM * HID].reshape(n, DIM, HID)
    b1 = ens[:, DIM * HID:DIM * HID + HID]
    W2 = ens[:, DIM * HID + HID:DIM * HID + 2 * HID]
    b2 = ens[:, DIM * HID + 2 * HID]
    return np.einsum('nih,nh->ni', W1, W2) @ X.T + ((b1 * W2).sum(1) + b2)[:, None]


def forward(X, ens):
    """Model-averaged prediction of every ensemble member, (N, m), and the four model-averaging weights."""
    s = softmax(ens[:, 4 * ANN:4 * ANN + 4])
    w = [s[:, k].reshape(-1, 1) for k in range(4)]
    total = sum(w)             # the softmax weights already sum to 1 up to rounding; the division is kept so that
                               # the saved fits are reproduced to the last digit
    w = [x / total for x in w]
    return sum(arm(x, ens[:, k * ANN:(k + 1) * ANN]) * w[k] for k, x in enumerate(X)), w


def update(ens, G, y, fudging_var, rng):
    """One ensemble Kalman update,  u_j <- u_j + C (D + s2 I)^-1 (y + z_j - G(u_j)) + eta_j,  with
    C = cov(u, G(u)), D = cov(G(u)), z_j ~ N(0, s2 I), eta_j ~ N(0, fudging_var I) and s2 = softplus(mean variance state).
    G (N, m) holds the current predictions of the N members on the m rows of the batch."""
    N, m = G.shape
    A = ens - ens.mean(0)
    B = G - G.mean(0)
    s2 = softplus(ens[:, -4:-3].mean(0))[0]
    R = (y.reshape(1, -1) + rng.normal(scale=np.sqrt(s2), size=(N, m))) - G
    if N < m:      # same update through an N x N solve:  (s2 I_m + B'B/N)^-1 B' = B' (s2 I_N + BB'/N)^-1
        S = (B @ B.T) / N
        S[np.diag_indices(N)] += s2
        ens = ens + (R @ B.T) @ np.linalg.solve(S, A) / N
    else:
        D = (B.T @ B) / N
        D[np.diag_indices(m)] += s2
        ens = ens + R @ np.linalg.solve(D, (B.T @ A) / N)
    return ens + rng.normal(scale=np.sqrt(fudging_var), size=ens.shape)


def summarize(G, y):
    """Point predictions (ensemble mean), 95 % intervals (2.5 and 97.5 percentiles of the members) and the four metrics."""
    lo, hi = np.percentile(G, (2.5, 97.5), axis=0)
    lo, hi, y, pred = lo.reshape(-1, 1), hi.reshape(-1, 1), y.reshape(-1, 1), G.mean(0).reshape(-1, 1)
    return dict(rmse=float(np.sqrt(((y - pred) ** 2).mean())), pearson=float(pearsonr(pred.ravel(), y.ravel())[0]),
                coverage=float(((y >= lo) & (y <= hi)).mean()), width=float((hi - lo).mean())), pred, lo, hi


def label(scenario):
    """'all' -> 'Scenario 1'; any other name (your own embeddings) is returned as it is."""
    return SCENARIOS.get(scenario, scenario).split(" (")[0]


def load(arms, scenario, n_train=None):
    """The four 100-d embeddings (stored in single precision, used in double precision) and the response (single
    precision), split into train and test rows. The rows are those of the paper (TRAIN, TEST), unless n_train is
    given: then the first n_train rows of the file are the training rows and the rest the test rows."""
    z = np.load(arms)
    X = [z[f"{scenario}_{k}"].astype("float64") for k in range(1, 5)]
    y = z["y"]
    tr, te = (TRAIN, TEST) if n_train is None else (slice(0, n_train), slice(n_train, None))
    return [x[tr] for x in X], y[tr].astype("float32"), [x[te] for x in X], y[te].astype("float32")


def run(scenario, seed, arms="embeddings/arms.npz", outdir="rerun/results", save_ensemble=False, verbose=True,
        n_train=None, **settings):
    """Fit MEnKF-ANN on the training rows and evaluate on the test rows. Writes <scenario>_seed<seed>.json (metrics,
    weights, per-update history) and .npz (test predictions, observed values, interval limits, test row order).
    settings: any entry of PAPER, to replace its value."""
    c = {**PAPER, **settings}
    t0 = time.time()
    random.seed(seed)
    rng = np.random.default_rng(seed)
    X_tr, y_tr, X_te, y_te = load(arms, scenario, n_train)
    y_tr = y_tr.reshape(-1, 1)
    rows = random.sample(range(len(y_te)), k=len(y_te))            # the test rows are shuffled; their order is saved as `rows`
    X_te = [x[rows] for x in X_te]; y_te = y_te[rows].reshape(-1, 1)

    ens = np.hstack([rng.normal(scale=np.sqrt(c["var_weights"]), size=(c["size_ens"], ANN)) for _ in range(4)]
                    + [rng.normal(scale=np.sqrt(c["var_weight_weights"]), size=(c["size_ens"], 4)),
                       np.hstack([rng.normal(scale=np.sqrt(c["var_D"]), size=(c["size_ens"], 1)), np.zeros((c["size_ens"], 3))])])
    assert ens.shape[1] == STATE

    order = random.sample(range(len(y_tr)), k=len(y_tr))
    batches = [order[i:i + c["batch_size"]] for i in range(0, len(order), c["batch_size"])]
    G_tr, _ = forward(X_tr, ens)
    best_rmse, ref_rmse, stall, history, best, stop = 1e4, 1e4, 0, [], None, False
    for epoch in range(c["max_epochs"]):
        batches = random.sample(batches, len(batches))
        for b in batches:
            ens = update(ens, G_tr[:, b], y_tr[b], c["fudging_var"], rng)
            G_tr, w = forward(X_tr, ens)
            rmse_tr = float(np.sqrt(((y_tr.ravel() - G_tr.mean(0)) ** 2).mean()))
            m, pred, lo, hi = summarize(forward(X_te, ens)[0], y_te)
            history.append(dict(epoch=epoch, rmse_train=rmse_tr, **m, weights=[round(float(x.mean()), 4) for x in w]))
            if rmse_tr < ref_rmse * (1 - c["min_delta"]):          # early stopping on the training RMSE
                ref_rmse, stall = rmse_tr, 0
            else:
                stall += 1
            if rmse_tr < best_rmse:                                # the reported update: lowest training RMSE
                best_rmse = rmse_tr
                best = dict(scenario=scenario, seed=seed, rmse_train=rmse_tr, **m, weights=[float(x.mean()) for x in w],
                            sigma2=float(softplus(ens[:, -4:-3].mean(0))[0]), update=len(history))
                arrays = dict(pred=pred.ravel(), y=y_te.ravel(), lower=lo.ravel(), upper=hi.ravel(), rows=np.array(rows))
                if save_ensemble:
                    best_ens = ens.copy()
            if stall >= c["patience"]:
                stop = True
                break
        if stop:
            break
    best.update(updates=len(history), stopped_by_rule=stop, settings=c, seconds=round(time.time() - t0))
    os.makedirs(outdir, exist_ok=True)
    tag = f"{outdir}/{scenario}_seed{seed}"
    with open(tag + ".json", "w") as f:
        json.dump({"best": best, "history": history}, f, indent=1)
    np.savez(tag + ".npz", **arrays)
    if save_ensemble:
        np.save(tag + "_ensemble.npy", best_ens)                   # the reported ensemble, N x 3276
    if verbose:
        print(f"{label(scenario)}, seed {seed}: stopped after {len(history)} updates, reported update {best['update']}; test RMSPE "
              f"{best['rmse']:.3f}, rho {best['pearson']:.3f}, coverage {100 * best['coverage']:.2f} %, width {best['width']:.2f} "
              f"({best['seconds']} s)", flush=True)
    return best


def run_all(arms="embeddings/arms.npz", outdir="rerun/results", scenarios=("all", "abl"), seeds=range(1, 11), workers=None,
            n_train=None, **settings):
    """One fit per scenario and seed, in parallel processes; with the defaults, the 20 fits of the paper (2 scenarios
    x 10 seeds). The fitted ensemble of the first seed is saved too (seed 1 in the paper)."""
    seeds = list(seeds)
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "2")                              # threads per worker; the results do not depend on it
    fresh = multiprocessing.get_context("spawn")                 # new processes, so that the thread limit holds on every system
    with ProcessPoolExecutor(workers, mp_context=fresh) as pool:
        jobs = [pool.submit(run, sc, s, arms, outdir, s == seeds[0], False, n_train, **settings)
                for sc in scenarios for s in seeds]
        for j in as_completed(jobs):
            b = j.result()
            print(f"{label(b['scenario'])}, seed {b['seed']:2d}: {b['updates']} updates, test RMSPE {b['rmse']:.3f}, "
                  f"coverage {100 * b['coverage']:.2f} %, width {b['width']:.2f} ({b['seconds']} s)", flush=True)


def predict(ens, X):
    """Predictive mean and 95 % interval limits from a trained ensemble; X is the list of the four (m, 100) embeddings."""
    G, _ = forward(X, ens)
    lo, hi = np.percentile(G, (2.5, 97.5), axis=0)
    return G.mean(0), lo, hi
