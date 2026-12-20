import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

SCORE_SPECS = [("C_random", "z_random", "instability"),
               ("C_block", "z_block", "instability"),
               ("C_jitter", "z_jitter", "instability"),
               ("C_hull", "z_hull", "instability"),
               ("C_moment", "z_moment", "instability"),
               ("C_single", "z_single_1500", "instability"),
               ("C_count", "log_n", "support")]

F2 = ["log_n", "log_s", "z_hull", "z_moment"]
F3 = ["z_random", "z_block", "z_jitter",
      "mst_med_over_s", "mst_q75_over_s", "mst_q90_over_s",
      "mst_max_over_s",
      "beta0_375_over_n", "beta0_750_over_n", "beta0_1500_over_n",
      "beta0_3000_over_n", "beta0_6000_over_n"]
F4 = F2 + F3
FORBIDDEN = {"dbar_b_ref", "d_beta", "ms_ari", "hull_iou_ref",
             "merge_err", "C_topo", "C_random", "C_block", "C_jitter",
             "C_hull", "C_moment", "C_single", "C_count"}
GROUPS = {"F2": F2, "F3": F3, "F4": F4}
FAMS = ["random", "block", "jitter"]
LOGIT = dict(C=1.0, solver="lbfgs", max_iter=2000)
FULL_TABLE_MAX_EVENTS = 8


def ecdf_factory(train_vals):
    srt = np.sort(np.asarray(train_vals, dtype=float))
    n = len(srt)
    return lambda z: np.searchsorted(srt, np.asarray(z, dtype=float),
                                     side="right") / n


def hand_scores(train_refs, rows, epsilon):
    out = {}
    for col, src, orient in SCORE_SPECS:
        f = ecdf_factory(train_refs[src].to_numpy())
        v = f(rows[src].to_numpy())
        out[col] = v if orient == "support" else 1.0 - v
    cm = np.stack([np.maximum(out["C_random"], epsilon),
                   np.maximum(out["C_block"], epsilon),
                   np.maximum(out["C_jitter"], epsilon)])
    out["C_topo"] = np.exp(np.log(cm).mean(axis=0))
    return out


def bal_acc(y, score, thr):
    pred = score >= thr
    tpr = (pred & (y == 1)).sum() / max((y == 1).sum(), 1)
    tnr = (~pred & (y == 0)).sum() / max((y == 0).sum(), 1)
    return 0.5 * (tpr + tnr)


def pick_threshold(y_tr, s_tr):
    grid = np.unique(np.quantile(s_tr, np.linspace(0.005, 0.995, 199)))
    accs = [bal_acc(y_tr, s_tr, t) for t in grid]
    return float(grid[int(np.argmax(accs))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datadir", default=None,
                    help="data-layer directory (default: frozen D6 layer)")
    ap.add_argument("--selection", default=None,
                    help="selection CSV with in_discovery_set for the "
                         "C6 panel")
    args = ap.parse_args()
    if args.datadir:
        ddir = Path(args.datadir)
    else:
        ddir = Path("data/processed")
    in_pq = ddir / "scored_table.parquet"
    print(f"[info] scored table: {in_pq}")

    df = pd.read_parquet(in_pq)
    refs = df[df["is_reference"]]
    events = sorted(df["event_id"].unique())
    n_events = len(events)
    k = int(refs.groupby("event_id").size().iloc[0])
    n_refs = len(refs)
    n_cal = (n_events - 1) * k
    epsilon = 1.0 / (2.0 * n_cal)
    print(f"[info] events={n_events}  K={k}  n_cal={n_cal}  "
          f"EPSILON=1/(2*{n_cal})={epsilon:.6f}")

    lab = df[(~df["is_reference"])
             & (df["severity_idx"].isin([0, 2, 3]))].copy()
    lab["y"] = (lab["severity_idx"] >= 2).astype(int)
    n_lab_expected = n_refs * 90
    if len(lab) != n_lab_expected:
        sys.exit(f"[FATAL] {len(lab)} labeled rows, expected "
                 f"{n_lab_expected}")
    assert not (set(F4) & FORBIDDEN), "leakage: forbidden feature"
    if not np.isfinite(lab[F4].to_numpy()).all():
        sys.exit("[FATAL] non-finite features")
    cond = lab.groupby(["event_id", "ref_id", "family",
                        "severity_idx"]).size()
    if cond.nunique() != 1:
        sys.exit("[FATAL] uneven condition sizes")
    lab["w"] = 1.0 / cond.iloc[0]
    print(f"[info] rows={len(lab)}  pi_sev={lab['y'].mean():.3f}  "
          f"per-condition weight={lab['w'].iloc[0]:.2f}")

    methods = ["F1_topo", "R_count", "R_hull", "R_moment", "R_single",
               "size_only", "F2", "F3", "F4"]
    metric_rows, coef_rows, pred_parts = [], [], []
    sens_auc = {0.1: [], 10.0: []}

    for held in events:
        tr = lab[lab["event_id"] != held]
        te = lab[lab["event_id"] == held].copy()
        tr_refs = refs[refs["event_id"] != held]
        if len(tr_refs) != n_cal:
            sys.exit(f"[FATAL] fold {held}: corpus {len(tr_refs)} != "
                     f"{n_cal}")
        assert held not in set(tr["event_id"]), "leakage: fold split"

        hs_tr = hand_scores(tr_refs, tr, epsilon)
        hs_te = hand_scores(tr_refs, te, epsilon)
        for c in ("C_topo", "C_count", "C_hull", "C_moment", "C_single"):
            stored = te[c].to_numpy()
            if not np.allclose(hs_te[c], stored, atol=1e-12):
                sys.exit(f"[FATAL] fold {held}: recomputed {c} != "
                         f"script-10 values")
        scores_tr = {"F1_topo": 1 - hs_tr["C_topo"],
                     "R_count": 1 - hs_tr["C_count"],
                     "R_hull": 1 - hs_tr["C_hull"],
                     "R_moment": 1 - hs_tr["C_moment"],
                     "R_single": 1 - hs_tr["C_single"],
                     "size_only": -tr["log_n"].to_numpy()}
        scores_te = {"F1_topo": 1 - hs_te["C_topo"],
                     "R_count": 1 - hs_te["C_count"],
                     "R_hull": 1 - hs_te["C_hull"],
                     "R_moment": 1 - hs_te["C_moment"],
                     "R_single": 1 - hs_te["C_single"],
                     "size_only": -te["log_n"].to_numpy()}

        y_tr = tr["y"].to_numpy()
        w_tr = tr["w"].to_numpy()
        for g, cols in GROUPS.items():
            sc = StandardScaler().fit(tr[cols].to_numpy())
            Xtr = sc.transform(tr[cols].to_numpy())
            Xte = sc.transform(te[cols].to_numpy())
            m = LogisticRegression(**LOGIT).fit(Xtr, y_tr,
                                                sample_weight=w_tr)
            scores_tr[g] = m.predict_proba(Xtr)[:, 1]
            scores_te[g] = m.predict_proba(Xte)[:, 1]
            for feat, cf in zip(cols, m.coef_[0]):
                coef_rows.append({"fold": held, "group": g,
                                  "feature": feat, "coef": float(cf)})
            if g == "F4":
                for c_alt in sens_auc:
                    m2 = LogisticRegression(**{**LOGIT, "C": c_alt}).fit(
                        Xtr, y_tr, sample_weight=w_tr)
                    sens_auc[c_alt].append(roc_auc_score(
                        te["y"], m2.predict_proba(Xte)[:, 1]))

        y_te = te["y"].to_numpy()
        pi = float(np.average(y_tr, weights=w_tr))
        brier_null = float(np.mean((pi - y_te) ** 2))
        for meth in methods:
            s_te = scores_te[meth]
            thr = pick_threshold(y_tr, scores_tr[meth])
            row = {"method": meth, "fold": held, "scope": "all",
                   "auroc": roc_auc_score(y_te, s_te),
                   "auprc": average_precision_score(y_te, s_te),
                   "bal_acc": bal_acc(y_te, s_te, thr)}
            if meth in GROUPS:
                brier = float(np.mean((s_te - y_te) ** 2))
                row["brier"] = brier
                row["bss"] = 1.0 - brier / brier_null
            metric_rows.append(row)
            for fam in FAMS:
                mask = (te["family"] == fam).to_numpy()
                metric_rows.append(
                    {"method": meth, "fold": held, "scope": fam,
                     "auroc": roc_auc_score(y_te[mask], s_te[mask])})
        keep = te[["event_id", "ref_id", "family", "severity_idx",
                   "replicate", "y"]].copy()
        for meth in methods:
            keep[f"s_{meth}"] = scores_te[meth]
        pred_parts.append(keep)

    met = pd.DataFrame(metric_rows)
    coefs = pd.DataFrame(coef_rows)
    preds = pd.concat(pred_parts, ignore_index=True)

    def macro(meth, scope, col="auroc", folds=None):
        sub = met[(met["method"] == meth) & (met["scope"] == scope)]
        if folds is not None:
            sub = sub[sub["fold"].isin(folds)]
        v = sub[col]
        return v.mean(), v.min(), v.max()

    print(f"\n=== A. OVERALL (macro across {n_events} held-out fires; "
          "AUPRC baseline = 0.667) ===")
    for meth in methods:
        a, lo, hi = macro(meth, "all")
        sub = met[(met["method"] == meth) & (met["scope"] == "all")]
        line = (f"{meth:>9}: AUROC {a:.3f} [{lo:.3f}..{hi:.3f}]  "
                f"AUPRC {sub['auprc'].mean():.3f}  "
                f"balacc {sub['bal_acc'].mean():.3f}")
        if meth in GROUPS:
            line += (f"  Brier {sub['brier'].mean():.3f}  "
                     f"BSS {sub['bss'].mean():+.3f}")
        print(line)
    pooled = {m: roc_auc_score(preds["y"], preds[f"s_{m}"])
              for m in methods}
    print("[secondary, pooled AUROC] " +
          "  ".join(f"{m} {v:.3f}" for m, v in pooled.items()))

    print("\n=== B. PER-FAMILY AUROC (macro) ===")
    tab = pd.DataFrame({fam: {m: macro(m, fam)[0] for m in methods}
                        for fam in FAMS}).round(3)
    print(tab.to_string())

    print("\n=== C. DELTAS PER HELD-OUT FIRE ===")
    delta_rows = []
    for held in events:
        get = lambda m: met[(met["method"] == m)
                            & (met["fold"] == held)
                            & (met["scope"] == "all")]["auroc"].iloc[0]
        getj = lambda m: met[(met["method"] == m)
                             & (met["fold"] == held)
                             & (met["scope"] == "jitter")]["auroc"].iloc[0]
        delta_rows.append({"fold": held,
                           "d_topo(F4-F2)": get("F4") - get("F2"),
                           "d_nontopo(F4-F3)": get("F4") - get("F3"),
                           "jitter(F3-F1)": getj("F3") - getj("F1_topo")})
    dt = pd.DataFrame(delta_rows).set_index("fold").round(3)
    if n_events <= FULL_TABLE_MAX_EVENTS:
        print(dt.to_string())
    for c in dt.columns:
        v = dt[c]
        print(f"{c}: mean {v.mean():+.3f}  median {v.median():+.3f}  "
              f"range [{v.min():+.3f}, {v.max():+.3f}]  "
              f"positive {int((v > 0).sum())}/{n_events}")

    print("\n=== D. F4 STANDARDIZED COEFFICIENTS "
          "(median [min..max] across folds; descriptive associations) ===")
    c4 = coefs[coefs["group"] == "F4"].pivot(index="feature",
                                             columns="fold",
                                             values="coef")
    order = c4.median(axis=1).abs().sort_values(ascending=False).index
    for feat in order:
        r = c4.loc[feat]
        print(f"{feat:>18}: {r.median():+.3f}  "
              f"[{r.min():+.3f}..{r.max():+.3f}]")

    print("\n=== E. CALIBRATION (pooled OOF, 10 bins) ===")
    rel_rows = []
    for g in GROUPS:
        p = preds[f"s_{g}"].to_numpy()
        b = np.clip((p * 10).astype(int), 0, 9)
        for kbin in range(10):
            m = b == kbin
            if m.sum():
                rel_rows.append({"group": g, "bin": kbin,
                                 "n": int(m.sum()),
                                 "mean_pred": float(p[m].mean()),
                                 "frac_severe":
                                     float(preds["y"][m].mean())})
    rel = pd.DataFrame(rel_rows)
    show = rel[rel["group"] == "F4"].copy()
    show["gap"] = (show["mean_pred"] - show["frac_severe"]).round(3)
    print(show.round(3).to_string(index=False))
    big = rel[(rel["group"] == "F4") & (rel["n"] >= 100)]
    max_gap = float((big["mean_pred"] - big["frac_severe"]).abs().max())

    print(f"\n=== F. SENSITIVITY: F4 macro AUROC at C in {{0.1, 1, 10}} ===")
    a1, _, _ = macro("F4", "all")
    print(f"C=0.1: {np.mean(sens_auc[0.1]):.3f}   C=1.0: {a1:.3f}   "
          f"C=10: {np.mean(sens_auc[10.0]):.3f}")

    print("\n=== P-CHECKS (discovery-era Entry 4/6 lines, descriptive "
          "on this layer) ===")
    jit = {m: macro(m, "jitter")[0] for m in ("F1_topo", "F2", "F3", "F4")}
    zj = float(c4.loc["z_jitter"].median())
    zr = float(c4.loc["z_random"].median())
    print(f"jitter margin: F1 {jit['F1_topo']:.3f}  F3 {jit['F3']:.3f}  "
          f"F4 {jit['F4']:.3f}")
    print(f"coef signs: z_jitter {zj:+.3f}  z_random {zr:+.3f}")
    ov = {m: macro(m, "all")[0] for m in ("F2", "F3", "F4")}
    dtp = dt["d_topo(F4-F2)"]
    print(f"ordering: F4 {ov['F4']:.3f} vs F3 {ov['F3']:.3f} vs "
          f"F2 {ov['F2']:.3f}; Delta_topo positive "
          f"{int((dtp > 0).sum())}/{n_events}")
    bss4 = met[(met["method"] == "F4")
               & (met["scope"] == "all")]["bss"].mean()
    print(f"calibration: mean BSS {bss4:+.3f}, max |gap| "
          f"(bins n>=100) {max_gap:.3f}")

    if args.selection:
        sel = pd.read_csv(args.selection)
        if "in_discovery_set" in sel.columns:
            d6 = set(sel.loc[sel["in_discovery_set"], "event_id"]
                     .astype(str))
            c54 = [e for e in events if str(e) not in d6]
            f1c, _, _ = macro("F1_topo", "all", folds=c54)
            dt54 = dt.loc[c54, "d_topo(F4-F2)"]
            npos = int((dt54 > 0).sum())
            c6a = 0.45 <= f1c <= 0.55
            c6b = npos > len(c54) / 2
            print(f"\n=== G. C6 SECONDARY CHECKS "
                  f"(non-gating; Entry 9) ===")
            print(f"C6a F1_topo C54 macro AUROC = {f1c:.3f} in "
                  f"[0.45, 0.55] -> "
                  f"{'CONSISTENT' if c6a else 'NOT CONSISTENT'}")
            print(f"C6b Delta_topo positive in {npos}/{len(c54)} C54 "
                  f"folds (majority) -> "
                  f"{'CONSISTENT' if c6b else 'NOT CONSISTENT'}")

    met.to_csv(ddir / "exp3_metrics.csv", index=False)
    coefs.to_csv(ddir / "exp3_coefficients.csv", index=False)
    rel.to_csv(ddir / "exp3_reliability.csv", index=False)
    preds.to_parquet(ddir / "exp3_predictions.parquet", index=False)
    print(f"\n[done] {ddir}/exp3_metrics.csv / exp3_coefficients.csv / "
          f"exp3_reliability.csv / exp3_predictions.parquet")


if __name__ == "__main__":
    main()
