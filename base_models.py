"""Step 2 of 5. The two base models, DeepCDR and DualGCN, with 100-dimensional embeddings: train them, or load trained weights.

    python base_models.py --model cdr --batch 1024 --lr 1e-3 --epochs 100 --outdir rerun/models   # train DeepCDR
    python base_models.py --model gcn --batch 4096 --lr 2e-3 --epochs 110 --outdir rerun/models   # train DualGCN
                                                                               # (the settings of the saved models)
    python base_models.py --model cdr --device cpu --eval-weights models/cdr_seed0.weights.h5 --outdir rerun/check
                                                                               # load trained weights, write embeddings

Trains on the 55,371 training rows of D_dom, stops on the 13,843 validation rows, and writes to --outdir:
<model>_seed<seed>.weights.h5 (weights), .json (training record and metrics), .pred_*.npy (predictions) and
.emb_test.npz (the embeddings of the 17,316 D_tar rows, which build_arms.py puts into the form MEnKF-ANN reads).
While training it also keeps .best.weights.h5, the checkpoint of the best epoch so far.

Differences from the published DeepCDR and DualGCN
  * every modality sub-network ends in a 100-unit layer, batch-normalized and squashed by tanh (emb_*), and the
    omics embeddings are fused by one more such layer (emb_omics) before they meet the drug embedding
    -> all embeddings have the same dimension and scale, and MEnKF-ANN reads them as they are
  * deep supervision: besides the usual output, a linear read-out  a(drug emb) + b(omics emb)  is trained for
    the fused and for every single omics embedding (loss weight --aux), so the embeddings are directly
    informative about the response
  * the gene-expression input of DeepCDR is standardized (the raw values range from 0 to 14)
  * DualGCN, cell lines: copy number and expression each have their own sub-network (the published model reads
    them as two features of one gene graph), so that each has its own embedding. Every gene is standardized with
    its mean and standard deviation over the training rows, the standardized profile is multiplied once by the
    normalized gene-gene (STRING) adjacency matrix, and the result goes through two tanh layers and four ReLU
    layers that are shared by all genes and then averaged over the genes. The published model has graph
    convolutions in place of the four ReLU layers, i.e. it multiplies by the adjacency matrix before each of them
  * speed: a sub-network depends only on the drug or only on the cell line, so it is evaluated once per
    distinct drug / cell line in the mini-batch and the result is gathered per sample; the first mutation
    convolution is evaluated as a sparse product (the input is 0/1 with ~49 ones in 34,673). At inference this
    is the same function; in training, batch normalization and dropout then act once per distinct drug / cell
    line of the mini-batch, not once per row
  * large mini-batches (1024 for DeepCDR and 4096 for DualGCN in the saved models); the Adam learning rate rises linearly
    over --warmup epochs to --lr and then follows a cosine decay to --lr-min at the last epoch
  * after training, the batch-norm statistics are re-estimated in one dropout-free pass over all training rows
    (--recal-bn 1): the running averages kept during training lag behind the weights, and the embeddings
    produced at inference then differ from the ones the network was trained on. Saved weights already hold the
    re-estimated statistics, so with --eval-weights the pass is not repeated unless --recal-bn 1 is given
The loss is the mean squared error. Training stops early when the validation loss has not improved for 50 epochs
(this did not happen in the saved runs), and the weights of the epoch with the lowest validation loss are kept.

Seeds are set everywhere. On a CPU a rerun gives the same weights; GPU arithmetic is not bit-reproducible, so a
model retrained on a GPU lands close to the saved one, not on it.
"""
import argparse, json, os, sys, time
import numpy as np
p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=["cdr", "gcn"])
p.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
p.add_argument("--outdir", default="rerun/models", help="folder for the weights, metrics and embeddings")
p.add_argument("--data", default="data/prep.npz", help="the inputs written by prep.py")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=150)
p.add_argument("--patience", type=int, default=50)
p.add_argument("--aux", type=float, default=0.5)
p.add_argument("--lr-min", type=float, default=2e-5)
p.add_argument("--warmup", type=int, default=3)
p.add_argument("--batch", type=int, default=4096)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--emb", type=int, default=100)
p.add_argument("--bn-momentum", type=float, default=0.9)
p.add_argument("--threads", type=int, default=0, help="intra-op threads (0 = all)")
p.add_argument("--deterministic", type=int, default=1, help="1: tf op determinism on (same seed -> same weights on the CPU; GPU runs still differ)")
p.add_argument("--max-steps", type=int, default=0, help="timing run: this many steps, then exit")
p.add_argument("--limit-batches", type=int, default=0, help="smoke test")
p.add_argument("--eval-weights", default=None, help="skip training: load these weights and write predictions/embeddings")
p.add_argument("--check-sparse", action="store_true", help="compare the sparse mutation convolution with Conv2D and exit")
p.add_argument("--recal-bn", type=int, default=None, help="1: re-estimate the batch-norm statistics on the training rows (default: 1 after training, 0 with --eval-weights)")
a = p.parse_args()
if a.recal_bn is None:
    a.recal_bn = 0 if a.eval_weights else 1
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
# TensorFlow 2.15 now and then crashes in this graph clean-up pass when it first builds these models; without the pass
# every number is the same
tf.config.optimizer.set_experimental_options({"dependency_optimization": False})
if a.device == "cpu":
    tf.config.set_visible_devices([], "GPU")
if a.threads:
    tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
L = tf.keras.layers
HERE = os.path.dirname(os.path.abspath(__file__))
Z = np.load(os.path.join(HERE, a.data))
tf.keras.utils.set_random_seed(a.seed)            # python, numpy and tensorflow seeds
if a.deterministic:
    tf.config.experimental.enable_op_determinism()
E, MOM = a.emb, a.bn_momentum
BN = lambda: L.BatchNormalization(momentum=MOM)


def embed(h):
    """100 units -> batch norm -> tanh: bounded, unsaturated, same scale for every modality."""
    return L.Activation("tanh")(BN()(L.Dense(E)(h)))


class Dedup(L.Layer):
    """Run `inner` once per distinct index of the batch on rows of constant feature tables; gather per sample."""
    def __init__(self, tables, inner, **kw):
        super().__init__(**kw)
        self.tables = [tf.constant(t) for t in tables]
        self.inner = inner
    def call(self, idx, training=None):
        u, inv = tf.unique(idx)
        x = [tf.gather(t, u) for t in self.tables]
        e = self.inner(x if len(x) > 1 else x[0], training=training)
        return tf.gather(e, inv)


def drug_inner(widths, drop):
    f = L.Input((100, 75)); adj = L.Input((100, 100))
    h = f
    for w in widths:                                    # graph layers: adjacency product, Dense, batch norm, dropout
        h = L.Dot(1)([adj, h]); h = L.Dense(w, activation="relu")(h); h = BN()(h); h = L.Dropout(drop)(h)
    h = L.GlobalAvgPool1D()(h)
    return tf.keras.Model([f, adj], embed(h))


def dense_inner(n_in, normalize=None):
    x = L.Input((n_in,)); h = x
    if normalize is not None:
        norm = L.Normalization(); norm.adapt(normalize); h = norm(h)
    h = L.Dense(256, activation="tanh")(h); h = BN()(h); h = L.Dropout(0.2)(h)
    return tf.keras.Model(x, embed(h))


class MutEmbed(L.Layer):
    """Mutation sub-network of DeepCDR for all cell lines at once, then gathered per sample.
    Conv2D(50,(1,700),strides=5,tanh) -> MaxPool(1,5) -> Conv2D(30,(1,5),strides=2,relu) -> MaxPool(1,10) -> Flatten
    -> Dense(E) -> batch norm -> tanh. The first convolution is written as (sparse window matrix) @ kernel."""
    K, S, F = 700, 5, 50
    def __init__(self, mut, **kw):
        super().__init__(**kw)
        n, w = mut.shape
        self.n, self.P = n, (w - self.K) // self.S + 1
        rows, cols = [], []
        for c in range(n):
            for j in np.flatnonzero(mut[c]):
                p = np.arange(max(0, -(-(j - self.K + 1) // self.S)), min(self.P - 1, j // self.S) + 1)
                rows.append(c * self.P + p); cols.append(j - self.S * p)
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        o = np.lexsort((cols, rows))
        self.sp = tf.sparse.SparseTensor(np.stack([rows[o], cols[o]], 1).astype("int64"),
                                         np.ones(len(o), "float32"), (n * self.P, self.K))
        self.nnz = len(o)
        self.conv2 = L.Conv2D(30, (1, 5), strides=2, activation="relu")
        self.out = L.Dense(E); self.bn = BN()
    def build(self, shape):
        self.kernel = self.add_weight("kernel", (self.K, self.F), initializer="glorot_uniform")
        self.bias = self.add_weight("bias", (self.F,), initializer="zeros")
    def conv1(self):
        with tf.device("/CPU:0"):
            o = tf.sparse.sparse_dense_matmul(self.sp, self.kernel)
        return tf.tanh(tf.reshape(o, (self.n, 1, self.P, self.F)) + self.bias)
    def table(self, training=None):
        h = tf.nn.max_pool2d(self.conv1(), (1, 5), (1, 5), "VALID")
        h = self.conv2(h)
        h = tf.nn.max_pool2d(h, (1, 10), (1, 10), "VALID")
        return tf.tanh(self.bn(self.out(tf.reshape(h, (self.n, -1))), training=training))
    def call(self, idx, training=None):
        return tf.gather(self.table(training), idx)


def zscore(table):
    """Standardize every gene with its mean and standard deviation over the D_dom training rows; the same two
    numbers per gene are then used for every row (training, validation and D_tar)."""
    x = table[Z["train_c"]].astype("float64")
    m, s = x.mean(0), x.std(0)
    return ((table - m) / np.where(s > 0, s, 1.0)).astype("float32")


def cell_graph_inner(drop=0.10):
    """One omics type of DualGCN: one number per gene (already multiplied by the gene network), the same layers for
    every gene, then the average over the 691 genes."""
    x = L.Input((691, 1))
    h = L.Dense(32, activation="tanh")(x); h = L.Dropout(drop)(h)
    h = L.Dense(128, activation="tanh")(h); h = L.Dropout(drop)(h)
    for _ in range(4):
        h = L.Dense(256, activation="relu")(h); h = BN()(h); h = L.Dropout(drop)(h)
    h = L.GlobalAvgPool1D()(h)
    return tf.keras.Model(x, embed(h))


def build():
    d = L.Input((), dtype="int32", name="drug_index"); c = L.Input((), dtype="int32", name="cell_index")
    if a.model == "cdr":
        e_drug = Dedup([Z["drug_feat"], Z["drug_adj"]], drug_inner([256, 256, 100], 0.2), name="emb_drug")(d)
        e_expr = Dedup([Z["expr"]], dense_inner(691, Z["expr"]), name="emb_expr")(c)
        e_methy = Dedup([Z["methy"]], dense_inner(808), name="emb_methy")(c)
        e_mut = MutEmbed(Z["mut"], name="emb_mut")(c)
        e_omics = L.Activation("tanh", name="emb_omics")(BN()(L.Dense(E)(L.Concatenate()([e_methy, e_mut, e_expr]))))
        h = L.Concatenate()([e_omics, e_drug])
        h = L.Dense(300, activation="tanh")(h); h = L.Dropout(0.2)(h)
        h = L.Reshape((1, 300, 1))(h)
        h = L.Conv2D(30, (1, 150), activation="relu")(h); h = L.MaxPooling2D((1, 2))(h)
        h = L.Conv2D(10, (1, 5), activation="relu")(h); h = L.MaxPooling2D((1, 3))(h)
        h = L.Conv2D(5, (1, 5), activation="relu")(h); h = L.MaxPooling2D((1, 3))(h)
        h = L.Dropout(0.2)(h); h = L.Flatten()(h); h = L.Dropout(0.2)(h)
        embs = dict(drug=e_drug, expr=e_expr, methy=e_methy, mut=e_mut, omics=e_omics)
    else:
        e_drug = Dedup([Z["drug_feat"], Z["drug_adj"]], drug_inner([256, 128], 0.1), name="emb_drug")(d)
        # copy number and expression: standardize every gene, then multiply once by the gene-gene adjacency matrix
        cnv, expr = zscore(Z["cnv"]) @ Z["ppi"].T, zscore(Z["expr"]) @ Z["ppi"].T
        e_cnv = Dedup([cnv[:, :, None]], cell_graph_inner(), name="emb_cnv")(c)
        e_expr = Dedup([expr[:, :, None]], cell_graph_inner(), name="emb_expr")(c)
        e_omics = L.Activation("tanh", name="emb_omics")(BN()(L.Dense(E)(L.Concatenate()([e_cnv, e_expr]))))
        h = L.Concatenate()([e_omics, e_drug])
        h = L.Dense(256, activation="tanh")(h); h = L.Dropout(0.3)(h)
        h = L.Dense(128, activation="tanh")(h); h = L.Dropout(0.2)(h)
        h = L.Dense(10, activation="tanh")(h)
        embs = dict(drug=e_drug, cnv=e_cnv, expr=e_expr, omics=e_omics)
    out = L.Dense(1, name="ic50")(h)
    aux = [L.Add()([L.Dense(1)(embs["drug"]), L.Dense(1, use_bias=False)(embs[k])]) for k in embs if k != "drug"]
    aux = L.Concatenate(name="aux")(aux)
    return tf.keras.Model([d, c], [out, aux], name=a.model), tf.keras.Model([d, c], embs)


def ds(split, shuffle, batch=None):
    d, c, y = Z[split + "_d"], Z[split + "_c"], Z[split + "_y"].astype("float32")
    s = tf.data.Dataset.from_tensor_slices(((d, c), (y, y)))
    if shuffle:
        s = s.shuffle(len(y), seed=a.seed, reshuffle_each_iteration=True)
    s = s.batch(batch or a.batch)
    if a.limit_batches:
        s = s.take(a.limit_batches)
    return s.prefetch(4)


if a.check_sparse:
    m = MutEmbed(Z["mut"]); m(tf.constant([0, 1]))
    m.kernel.assign(tf.random.normal(m.kernel.shape) * 0.05); m.bias.assign(tf.random.normal(m.bias.shape) * 0.1)
    sp = m.conv1().numpy()
    ids = [0, 7, 100, 333, 524, int(np.argmax(Z["mut"].sum(1)))]
    x = tf.constant(Z["mut"][ids][:, None, :, None])
    with tf.device("/CPU:0"):
        dn = tf.tanh(tf.nn.conv2d(x, tf.reshape(m.kernel, (1, 700, 1, 50)), (1, 5), "VALID") + m.bias).numpy()
    print("sparse conv nnz", m.nnz, "out", sp.shape, "dense", dn.shape, "max abs diff", float(np.abs(sp[ids] - dn).max()),
          "embedding table", m.table().shape)
    sys.exit(0)

model, emb_model = build()
aux_loss = lambda yt, yp: tf.reduce_mean(tf.square(tf.reshape(yt, (-1, 1)) - yp))
model.compile(loss={"ic50": "mse", "aux": aux_loss}, loss_weights={"ic50": 1.0, "aux": a.aux},
              optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=a.lr),
              metrics={"ic50": [tf.keras.metrics.RootMeanSquaredError(name="rmse")]})
spe = int(np.ceil(len(Z["train_y"]) / a.batch))
print(model.name, "params", model.count_params(), "device", a.device, "batch", a.batch, "lr", a.lr, "steps/epoch", spe, flush=True)

if a.max_steps:
    t = time.time(); model.fit(ds("train", True).take(2), epochs=1, verbose=0); warm = time.time() - t
    t = time.time(); h = model.fit(ds("train", True).take(a.max_steps), epochs=1, verbose=0); dt = (time.time() - t) / a.max_steps
    t = time.time(); ev = model.evaluate(ds("valid", False), verbose=0); de = time.time() - t
    print(f"TIMING {a.model} {a.device} batch {a.batch}: warmup {warm:.1f}s; {dt:.3f} s/step -> {dt * spe:.0f} s/epoch "
          f"(+{de:.1f} s validation); loss {h.history['ic50_loss'][0]:.3f}; val mse {ev[1]:.3f} aux {ev[2]:.3f}", flush=True)
    sys.exit(0)


class Log(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs=None): self.t0 = time.time(); self.best = 1e9
    def on_epoch_end(self, epoch, logs=None):
        self.best = min(self.best, logs["val_ic50_loss"])
        print(f"epoch {epoch + 1:4d}  loss {logs['ic50_loss']:.4f}  aux {logs['aux_loss']:.4f}  val_loss {logs['val_ic50_loss']:.4f}  "
              f"val_aux {logs['val_aux_loss']:.4f}  val_rmse {np.sqrt(logs['val_ic50_loss']):.4f}  best_val_rmse {np.sqrt(self.best):.4f}  "
              f"lr {float(self.model.optimizer.learning_rate):.1e}  elapsed {(time.time() - self.t0) / 60:.1f} min", flush=True)


def lr_at(epoch):                                    # linear warm-up, then cosine decay over the fixed epoch budget
    if epoch < a.warmup:
        return a.lr * (epoch + 1) / a.warmup
    return a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + np.cos(np.pi * (epoch - a.warmup) / max(1, a.epochs - a.warmup)))


os.makedirs(os.path.join(HERE, a.outdir), exist_ok=True)
out = os.path.join(HERE, a.outdir, f"{a.model}_seed{a.seed}")
cbs = [] if a.eval_weights else [tf.keras.callbacks.LearningRateScheduler(lr_at),
       tf.keras.callbacks.EarlyStopping(monitor="val_ic50_loss", patience=a.patience, mode="min"),
       tf.keras.callbacks.ModelCheckpoint(out + ".best.weights.h5", monitor="val_ic50_loss", save_best_only=True,
                                          save_weights_only=True, mode="min"), Log()]
t0 = time.time()
if a.eval_weights:
    model.load_weights(a.eval_weights)
    class _H: history = {"loss": [0.0], "val_ic50_loss": [0.0]}
    hist = _H()
else:
    hist = model.fit(ds("train", True), epochs=a.epochs, verbose=0, validation_data=ds("valid", False), callbacks=cbs)
mins = (time.time() - t0) / 60
if not a.eval_weights:
    model.load_weights(out + ".best.weights.h5")
res = {"model": a.model, "seed": a.seed, "batch": a.batch, "lr": a.lr, "epochs_run": len(hist.history["loss"]),
       "best_epoch": int(np.argmin(hist.history["val_ic50_loss"])) + 1, "minutes": mins, "aux": a.aux, "history": hist.history}
if a.eval_weights:                                       # re-evaluation of a trained model: keep its training record,
    keep = ["batch", "lr", "epochs_run", "best_epoch", "minutes", "aux", "history"]   # which is the .json beside the weights
    if not a.recal_bn:                                   # weights used as saved: what was recorded about them still holds
        keep += ["valid_rmse_before_bn_reestimation", "bn_reestimation"]
    beside = a.eval_weights[:-len(".weights.h5")] + ".json" if a.eval_weights.endswith(".weights.h5") else out + ".json"
    record = [f for f in (beside, out + ".json") if os.path.exists(f)]
    if record:
        old = json.load(open(record[0]))
        res.update({k: old[k] for k in keep if k in old})
    else:                                                # no record of how these weights were trained
        res.update({k: None for k in ("batch", "lr", "epochs_run", "best_epoch", "minutes", "history")})


def sublayers(l, acc):
    for c in list(getattr(l, "layers", [])) + [getattr(l, k, None) for k in ("inner", "bn", "conv2", "out")]:
        if c is not None:
            sublayers(c, acc)
    acc.append(l)
    return acc


def valid_rmse():
    pr = model.predict(ds("valid", False, 4096), verbose=0)[0].ravel()
    return float(np.sqrt(np.mean((pr - Z["valid_y"]) ** 2)))


if a.recal_bn and not a.limit_batches:
    # one pass over ALL training rows, dropout off, batch-norm momentum 0: the stored statistics become the exact
    # statistics of the trained network on the training rows (every drug / cell line is in this single batch)
    ls_ = sublayers(model, [])
    bns = [l for l in ls_ if isinstance(l, L.BatchNormalization)]; drops = [l for l in ls_ if isinstance(l, L.Dropout)]
    stats = lambda: [np.concatenate([l.moving_mean.numpy().ravel(), l.moving_variance.numpy().ravel()]).astype("float64") for l in bns]
    keep = [(l, l.rate) for l in drops] + [(l, l.momentum) for l in bns]
    res["valid_rmse_before_bn_reestimation"] = valid_rmse()
    for l in drops: l.rate = 0.0
    for l in bns: l.momentum = 0.0
    s0 = stats()
    with tf.device("/CPU:0"):
        model([tf.constant(Z["train_d"]), tf.constant(Z["train_c"])], training=True); s1 = stats()
        model([tf.constant(Z["train_d"]), tf.constant(Z["train_c"])], training=True); s2 = stats()
    for l, v in keep:
        if isinstance(l, L.Dropout): l.rate = v
        else: l.momentum = v
    rel = lambda x, y: float(max(np.linalg.norm(u - v) / (np.linalg.norm(u) + 1e-12) for u, v in zip(x, y)))
    res["bn_reestimation"] = {"layers": len(bns), "dropout_layers": len(drops), "max_rel_change": rel(s0, s1), "max_rel_change_second_pass": rel(s1, s2)}
    print(f"BN re-estimation: {len(bns)} batch-norm layers, {len(drops)} dropout layers; largest relative change of the stored statistics "
          f"{rel(s0, s1):.3f} (a second pass changes them by {rel(s1, s2):.1e}); valid RMSE before {res['valid_rmse_before_bn_reestimation']:.4f}", flush=True)
model.save_weights(out + ".weights.h5")                  # the released weights
for split in ("train", "valid", "test"):
    pr, ax = model.predict(ds(split, False, 4096), verbose=0); pr = pr.ravel()
    res[split + "_aux_rmse"] = [float(np.sqrt(np.mean((ax[:, k] - Z[split + "_y"][:len(pr)]) ** 2))) for k in range(ax.shape[1])]
    y = Z[split + "_y"][:len(pr)]
    res[split + "_rmse"] = float(np.sqrt(np.mean((pr - y) ** 2))); res[split + "_pearson"] = float(np.corrcoef(pr, y)[0, 1])
    np.save(out + f".pred_{split}.npy", pr)
    if split == "test" and not a.limit_batches:          # D_tar embeddings, in the pipeline's row order
        e = emb_model.predict(ds(split, False, 4096), verbose=0)
        np.savez(out + ".emb_test.npz", y=y, drug_index=Z["test_d"], cell_index=Z["test_c"], **{k: v.astype("float32") for k, v in e.items()})
res["fingerprint"] = repr(float(sum(np.abs(w).astype("float64").sum() for w in model.get_weights())))
json.dump(res, open(out + ".json", "w"), default=float)
print("FINGERPRINT sum|weights| =", res["fingerprint"], "valid RMSE =", repr(res["valid_rmse"]), flush=True)
how = f"weights of {a.eval_weights}" if a.eval_weights else f"{res['epochs_run']} epochs (best {res['best_epoch']}) in {mins:.1f} min"
print(f"DONE {a.model}: {how}; train RMSE {res['train_rmse']:.4f}; "
      f"valid RMSE {res['valid_rmse']:.4f} r {res['valid_pearson']:.4f}; D_tar RMSE {res['test_rmse']:.4f} r {res['test_pearson']:.4f}; "
      f"linear read-outs (drug + each omics emb) valid {np.round(res['valid_aux_rmse'], 3)} D_tar {np.round(res['test_aux_rmse'], 3)}", flush=True)
