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
