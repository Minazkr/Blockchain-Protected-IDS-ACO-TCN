# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["nsl", "edge"], default="nsl")
    ap.add_argument("--raw_dir", default=None,
                    help="nsl: /content/nsl_raw | edge: extraction dir (default /content/iiot)")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--first_seed", type=int, default=42)
    ap.add_argument("--n_seeds", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the code works")
    # NSL-KDD
    ap.add_argument("--label_mode", choices=list(LABEL_MODES), default="5",
                    help="5 = Normal/DoS/Probe/R2L/U2R | "
                         "merge = R2L+U2R as 'Rare' | drop = remove R2L and U2R")
    # Edge-IIoTset
    ap.add_argument("--zip", dest="zip_path", default="/content/drive/MyDrive/iiot.zip")
    ap.add_argument("--csv", dest="csv_name", default=None,
                    help="pick a csv inside the zip by substring, e.g. ML-EdgeIIoT")
    ap.add_argument("--edge_groups", choices=["full", "family"], default="full",
                    help="full = every attack type | family = Normal/DoS/Probe/R2L")
    ap.add_argument("--edge_min_count", type=int, default=0,
                    help="merge classes with fewer train rows into 'Other'")
    ap.add_argument("--max_rows", type=int, default=0,
                    help="stratified subsample (0 = use everything)")
    ap.add_argument("--max_card", type=int, default=50,
                    help="drop text columns with more unique values than this")
    ap.add_argument("--edge_expect_classes", type=int, default=None,
                    help="abort if the resulting class count differs (e.g. 15 for the paper)")
    ap.add_argument("--k", type=int, default=None, help="override CONFIG['k'] (subset size)")
    ap.add_argument("--class_weight", choices=["balanced", "none"], default=None,
                    help="override CONFIG['class_weight']")
    ap.add_argument("--no_plot", action="store_true")
    # parse_known_args: ignore Jupyter/Colab kernel args (-f kernel-*.json) and the like
    args, unknown = ap.parse_known_args(argv)
    if unknown:
        print(f"[info] ignoring unrecognized args: {unknown}")

    cfg = dict(CONFIG)
    cfg["dataset"] = args.dataset
    if args.k is not None:
        cfg["k"] = args.k
    if args.class_weight is not None:
        cfg["class_weight"] = None if args.class_weight == "none" else args.class_weight
    if args.smoke:
        cfg.update(n_iters=2, n_ants=3, epochs=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  dataset={args.dataset}")

    if args.dataset == "nsl":
        set_label_mode(args.label_mode)
        cfg["label_mode"] = args.label_mode
        raw_dir = Path(args.raw_dir or "/content/nsl_raw")
        out_dir = Path(args.out_dir or "/content/nsl_ig_aco_tcn") / f"mode_{args.label_mode}"
        schema = dict(features=NSL_COLS, cat=NSL_CAT, num=NSL_NUM)

        tr_full = load_split("KDDTrain+.txt", raw_dir, args.label_mode)
        te_df = load_split("KDDTest+.txt", raw_dir, args.label_mode)
        if args.smoke:
            tr_full = tr_full.sample(n=min(8000, len(tr_full)), random_state=0).reset_index(drop=True)
            te_df = te_df.sample(n=min(3000, len(te_df)), random_state=0).reset_index(drop=True)
        else:
            expected = {"5": (125973, 22544), "merge": (125973, 22544),
                        "drop": (124926, 19590)}[args.label_mode]
            assert (len(tr_full), len(te_df)) == expected, \
                f"unexpected NSL-KDD sizes {(len(tr_full), len(te_df))}, expected {expected}"
    else:
        raw_dir = Path(args.raw_dir or "/content/iiot")
        out_dir = Path(args.out_dir or "/content/edge_iiot_ig_aco_tcn")
        tr_full, te_df, schema = load_edge(
            args.zip_path, raw_dir, csv_name=args.csv_name,
            max_rows=0 if args.smoke else args.max_rows,
            max_card=args.max_card, groups=args.edge_groups,
            min_count=args.edge_min_count, seed=args.first_seed,
            expect_classes=args.edge_expect_classes)
        cfg["label_mode"] = f"edge_{args.edge_groups}"
        if args.smoke:
            tr_full = tr_full.sample(n=min(8000, len(tr_full)), random_state=0).reset_index(drop=True)
            te_df = te_df.sample(n=min(3000, len(te_df)), random_state=0).reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg["classes"] = CLASSES
    json.dump(cfg, open(out_dir / "config.json", "w"), indent=2)

    seeds = range(args.first_seed, args.first_seed + args.n_seeds)
    cfg["_report_seed"] = args.first_seed
    results, feats = [], []
    for seed in seeds:
        res, sel = run_seed(seed, cfg, tr_full, te_df, schema, out_dir, device)
        results.append(res)
        feats.append(sel)

    keys = ["acc", "macro_f1", "weighted_f1", "DR", "FAR"]
    rows = []
    for key in keys:
        vals = np.array([r[key] for r in results])
        rows.append(dict(metric=key, mean=vals.mean(),
                         sd=vals.std(ddof=1) if len(vals) > 1 else 0.0))
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary_test.csv", index=False)

    per_class = []
    for i, c in enumerate(CLASSES):
        p = np.array([r["precision"][i] for r in results])
        r_ = np.array([r["recall"][i] for r in results])
        per_class.append(dict(class_=c, support=int((te_df["y"] == i).sum()),
                              precision_mean=p.mean(),
                              precision_sd=p.std(ddof=1) if len(p) > 1 else 0.0,
                              recall_mean=r_.mean(),
                              recall_sd=r_.std(ddof=1) if len(r_) > 1 else 0.0))
    pd.DataFrame(per_class).to_csv(out_dir / "per_class_test.csv", index=False)

    pooled = np.sum([r["cm"] for r in results], axis=0)
    pd.DataFrame(pooled, index=CLASSES, columns=CLASSES).to_csv(out_dir / "pooled_confusion_test.csv")
    if not args.no_plot:
        plot_confusion(pooled, CLASSES, out_dir / "confusion_matrix.png",
                       title=f"Pooled confusion matrix ({args.dataset}, {len(results)} seeds)")

    from collections import Counter
    freq = Counter(f for s in feats for f in s)
    pd.DataFrame(freq.most_common(), columns=["feature", "times_selected"]).to_csv(
        out_dir / "feature_selection_frequency.csv", index=False)

    print(f"\n=== test set, dataset={args.dataset}, mean ± sd over seeds ===")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\n=== Per-class (%) ===")
    print(pd.DataFrame(per_class).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nOutputs in {out_dir}")


if __name__ == "__main__":
    main()_ == "__main__":
    main()
