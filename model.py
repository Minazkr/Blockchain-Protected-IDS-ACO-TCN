# ----------------------------------------------------------------------------
# Encoding (fit on train partition only)
# ----------------------------------------------------------------------------
def fit_encoders(train_df: pd.DataFrame, schema: dict):
    cat, num, feats = schema["cat"], schema["num"], schema["features"]

    enc = None
    if cat:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        enc.fit(train_df[cat].astype(str))

    med = train_df[num].astype(float).median() if num else None
    sc = StandardScaler()
    if num:
        sc.fit(train_df[num].astype(float).fillna(med))

    def transform(df: pd.DataFrame) -> np.ndarray:
        X = df[feats].copy()
        if cat:
            X[cat] = enc.transform(X[cat].astype(str))
        if num:
            X[num] = sc.transform(X[num].astype(float).fillna(med))
        return X.to_numpy(dtype=np.float32)

    return transform


# ----------------------------------------------------------------------------
# Discretisation for IG / MI (fit edges on train only)
# ----------------------------------------------------------------------------
def fit_bins(X: np.ndarray, n_bins: int):
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    return [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]


def apply_bins(X: np.ndarray, edges) -> np.ndarray:
    return np.column_stack([np.searchsorted(e, X[:, j], side="right")
                            for j, e in enumerate(edges)])


# ----------------------------------------------------------------------------
# Information gain (Eqs. 1-3) and mutual information
# ----------------------------------------------------------------------------
def information_gain(D: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Gain(S, A_j) = Entropy(S) - Entropy_Aj(S) = I(A_j; y), in bits (Eq. 3)."""
    return np.array([mutual_info_score(D[:, j], y) / LN2 for j in range(D.shape[1])])


def pairwise_mi(D: np.ndarray) -> np.ndarray:
    """MI(f_i, f_j) in bits, used by the redundancy term of Eq. 8."""
    n = D.shape[1]
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = mutual_info_score(D[:, i], D[:, j]) / LN2
    return M


# ----------------------------------------------------------------------------
# IG-guided ACO (Eqs. 4-8, Steps 1-4)
# ----------------------------------------------------------------------------
def ig_aco_select(Xtr, ytr, Xva, yva, cfg: dict, seed: int):
    rng = np.random.default_rng(seed)
    n = Xtr.shape[1]
    k = min(cfg["k"], n)

    edges = fit_bins(Xtr, cfg["n_bins"])
    Dtr = apply_bins(Xtr, edges)

    # Step 1, Eq. 6: eta_ij = Gain(S, A_j)
    gain = information_gain(Dtr, ytr)
    eta = gain
    # Step 2 + Step 3, Eq. 7: eta_guided = eta * Gain^lambda = Gain^(1+lambda)
    eta_guided = np.power(np.maximum(eta, 0.0) + 1e-12, 1.0 + cfg["lam"])

    M = pairwise_mi(Dtr)
    cache = {}

    def fitness(subset):
        """Eq. 8: Phi(S) = Acc_DT_val(S) - w * (2 / (k(k-1))) * sum_{i<j} MI(f_i, f_j)."""
        key = tuple(sorted(subset))
        if key not in cache:
            dt = DecisionTreeClassifier(max_depth=cfg["dt_depth"],
                                        min_samples_leaf=cfg["dt_leaf"],
                                        random_state=seed)
            dt.fit(Xtr[:, key], ytr)
            acc = accuracy_score(yva, dt.predict(Xva[:, key]))
            pair_sum = sum(M[key[a], key[b]] for a in range(k) for b in range(a + 1, k))
            redundancy = 2.0 / (k * (k - 1)) * pair_sum if k > 1 else 0.0
            cache[key] = acc - cfg["w"] * redundancy
        return cache[key]

    # Eq. 4: pheromone on feature nodes, bounded to [tau_min, tau_max]
    tau = np.ones(n)
    best_phi, best_subset = -np.inf, None
    history = []

    for _ in range(cfg["n_iters"]):
        solutions = []
        for _ in range(cfg["n_ants"]):
            subset, available = [], list(range(n))
            for _ in range(k):
                # Eq. 5: P_j ∝ tau_j^alpha * eta_guided_j^beta over unselected features
                w_ = (tau[available] ** cfg["alpha"]) * (eta_guided[available] ** cfg["beta"])
                total = w_.sum()
                if total > 0 and np.isfinite(total):
                    probs = w_ / total
                else:
                    probs = np.full(len(available), 1.0 / len(available))
                j = available.pop(rng.choice(len(available), p=probs))
                subset.append(j)
            f = fitness(subset)
            solutions.append((f, subset))
            if f > best_phi:
                best_phi, best_subset = f, list(subset)

        iter_f, iter_subset = max(solutions, key=lambda t: t[0])
        # Eq. 4: evaporation, then deposit by iteration-best and global-best fitness
        tau = (1.0 - cfg["rho"]) * tau
        for f, subset in [(iter_f, iter_subset), (best_phi, best_subset)]:
            tau[subset] += max(f, 0.0)
        tau = np.clip(tau, cfg["tau_min"], cfg["tau_max"])
        history.append(float(best_phi))

    return sorted(best_subset), float(best_phi), gain, history


# ----------------------------------------------------------------------------
# TCN classifier (Phase 3)
# ----------------------------------------------------------------------------
class TemporalBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel, dilation, dropout):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, dilation=dilation, padding=self.pad)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, dilation=dilation, padding=self.pad)
        self.drop = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def _chomp(self, x):
        return x[:, :, :-self.pad] if self.pad > 0 else x  # causal: drop future positions

    def forward(self, x):
        y = self.drop(self.relu(self._chomp(self.conv1(x))))
        y = self.drop(self.relu(self._chomp(self.conv2(y))))
        return self.relu(y + self.down(x))


class TCN(nn.Module):
    def __init__(self, n_classes, channels, kernel, dropout):
        super().__init__()
        layers, c_in = [], 1
        for i, c_out in enumerate(channels):
            layers.append(TemporalBlock(c_in, c_out, kernel, dilation=2 ** i, dropout=dropout))
            c_in = c_out
        self.net = nn.Sequential(*layers)
        self.fc = nn.Linear(c_in, n_classes)
        # receptive field: 1 + (kernel-1) * sum(dilations)
        self.rf = 1 + (kernel - 1) * sum(2 ** i for i in range(len(channels)))

    def forward(self, x):          # x: (batch, n_selected_features)
        h = self.net(x.unsqueeze(1))
        return self.fc(h.mean(dim=2))


@torch.no_grad()
def predict(model, X, device, bs=4096):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.as_tensor(X[i:i + bs], device=device)
        out.append(model(xb).argmax(dim=1).cpu().numpy())
    return np.concatenate(out)


def train_tcn(Xt, yt, Xv, yv, cfg: dict, seed: int, device):
    torch.manual_seed(seed)
    n_cls = len(CLASSES)
    model = TCN(n_cls, cfg["tcn_channels"], cfg["tcn_kernel"], cfg["tcn_dropout"]).to(device)
    if seed == cfg.get("_report_seed", seed):
        L = Xt.shape[1]
        flag = "  <-- WARNING: receptive field > sequence length" if model.rf > L else ""
        print(f"  TCN input [B, {L}, 1]  rf={model.rf}  classes={n_cls}{flag}")
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    weight = None
    if cfg["class_weight"] == "balanced":
        cnt = np.bincount(yt, minlength=n_cls)
        w = len(yt) / (n_cls * np.maximum(cnt, 1))
        weight = torch.tensor(w, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)

    loader = DataLoader(TensorDataset(torch.as_tensor(Xt), torch.as_tensor(yt, dtype=torch.long)),
                        batch_size=cfg["batch_size"], shuffle=True)
    best_f1, best_state = -1.0, None
    for ep in range(cfg["epochs"]):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        val_pred = predict(model, Xv, device)
        val_f1 = f1_score(yv, val_pred, average="macro", zero_division=0)
        print(f"    epoch {ep + 1}/{cfg['epochs']}  val macro-F1={val_f1 * 100:.2f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


# ----------------------------------------------------------------------------
# Metrics (DR / FAR as in the corrected definition)
# ----------------------------------------------------------------------------
def evaluate(y_true, y_pred):
    n_cls = len(CLASSES)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_cls)))
    tp = np.diag(cm).astype(float)
    pred_tot = cm.sum(axis=0).astype(float)
    true_tot = cm.sum(axis=1).astype(float)
    prec = np.divide(tp, pred_tot, out=np.zeros_like(tp), where=pred_tot > 0) * 100
    rec = np.divide(tp, true_tot, out=np.zeros_like(tp), where=true_tot > 0) * 100
    attacks = list(range(1, n_cls))                      # everything except Normal
    atk_total = cm[attacks, :].sum()
    dr = (atk_total - cm[attacks, 0].sum()) / atk_total * 100    # attacks flagged as any attack
    normal_total = cm[0, :].sum()
    far = (normal_total - cm[0, 0]) / normal_total * 100         # normal flagged as attack
    return dict(
        acc=accuracy_score(y_true, y_pred) * 100,
        macro_f1=f1_score(y_true, y_pred, average="macro", zero_division=0) * 100,
        weighted_f1=f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100,
        DR=dr, FAR=far, precision=prec, recall=rec, cm=cm,
    )


def plot_confusion(cm, classes, path, title="Confusion matrix"):
    """Save a normalised + raw confusion-matrix heatmap (no-op without matplotlib)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    cm = np.asarray(cm, dtype=float)
    row = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row, out=np.zeros_like(cm), where=row > 0)
    n = len(classes)
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * n + 2), max(5, 0.7 * n + 1.5)))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), classes, rotation=45, ha="right")
    ax.set_yticks(range(n), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{norm[i, j] * 100:.1f}\n({int(cm[i, j])})", ha="center", va="center",
                    fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row-normalised")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# One seed
# ----------------------------------------------------------------------------
def run_seed(seed, cfg, tr_full, te_df, schema, out_dir: Path, device):
    print(f"\n==================== seed {seed} ====================")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    idx_tr, idx_va = train_test_split(np.arange(len(tr_full)), test_size=cfg["val_fraction"],
                                      stratify=tr_full["y"].to_numpy(), random_state=seed)
    tr_part, va_part = tr_full.iloc[idx_tr], tr_full.iloc[idx_va]

    transform = fit_encoders(tr_part, schema)          # train partition only
    Xtr = transform(tr_part)
    Xva = transform(va_part)
    Xte = transform(te_df)
    ytr = tr_part["y"].to_numpy()
    yva = va_part["y"].to_numpy()
    yte = te_df["y"].to_numpy()
    print(f"train={len(ytr)}  val={len(yva)}  test={len(yte)}  classes={CLASSES}")
    print("  train dist:", {c: int((ytr == i).sum()) for i, c in enumerate(CLASSES)})
    print("  test  dist:", {c: int((yte == i).sum()) for i, c in enumerate(CLASSES)})

    keep = np.std(Xtr, axis=0) > 1e-12
    names = [c for c, k_ in zip(schema["features"], keep) if k_]
    Xtr, Xva, Xte = Xtr[:, keep], Xva[:, keep], Xte[:, keep]

    sel, best_phi, gain, history = ig_aco_select(Xtr, ytr, Xva, yva, cfg, seed)
    sel_names = [names[i] for i in sel]
    print(f"IG-ACO selected {len(sel)} features (best Phi={best_phi:.4f}): {sel_names}")

    model = train_tcn(Xtr[:, sel], ytr, Xva[:, sel], yva, cfg, seed, device)
    y_pred = predict(model, Xte[:, sel], device)
    res = evaluate(yte, y_pred)

    seed_dir = out_dir / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"feature": names, "IG_bits": gain[:len(names)]}).sort_values(
        "IG_bits", ascending=False).to_csv(seed_dir / "information_gain.csv", index=False)
    pd.DataFrame({"selected_feature": sel_names, "column_index": sel}).to_csv(
        seed_dir / "selected_features.csv", index=False)
    pd.DataFrame(res["cm"], index=CLASSES, columns=CLASSES).to_csv(seed_dir / "confusion_test.csv")
    json.dump({"seed": seed, "label_mode": cfg.get("label_mode"), "dataset": cfg.get("dataset"),
               "classes": CLASSES, "best_phi": best_phi, "aco_best_history": history,
               "selected": sel_names,
               **{k: float(res[k]) for k in ["acc", "macro_f1", "weighted_f1", "DR", "FAR"]}},
              open(seed_dir / "metrics.json", "w"), indent=2)
    print(f"TEST  acc={res['acc']:.2f}  macroF1={res['macro_f1']:.2f}  wF1={res['weighted_f1']:.2f}  "
          f"DR={res['DR']:.2f}  FAR={res['FAR']:.2f}")
    return res, sel_names
