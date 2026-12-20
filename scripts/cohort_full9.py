import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

D = Path("data/processed/x60")
F3A = ["mst_med_over_s", "mst_q75_over_s", "mst_q90_over_s",
       "mst_max_over_s",
       "beta0_375_over_n", "beta0_750_over_n", "beta0_1500_over_n",
       "beta0_3000_over_n", "beta0_6000_over_n"]
MSTQ = F3A[:4]
BETTI = F3A[4:]
FAMS = ["random", "block", "jitter"]
LOGIT = dict(C=1.0, solver="lbfgs", max_iter=2000)
SEED = 0


def load():
    t = pd.read_parquet(D / "scored_table.parquet")
    need = set(F3A + ["event_id", "ref_id", "family", "severity_idx",
                      "is_reference"])
    missing = need - set(t.columns)
    assert not missing, f"scored_table missing columns: {missing}"
    scol = next((c for c in ["robust_scale_m", "robust_scale", "s_m", "s"]
                 if c in t.columns), None)
    ncol = next((c for c in ["n_points", "n", "num_points"]
                 if c in t.columns), None)
    print(f"[load] rows {len(t)}   robust-scale col: {scol}   "
          f"n col: {ncol}")
    return t, scol, ncol


def condition_weights(lab: pd.DataFrame) -> np.ndarray:
    w = np.where(lab["is_reference"].to_numpy(), 1.0, 0.1)
    return w


def run_operational(t: pd.DataFrame):
    lab = t[(t["is_reference"])
            | ((~t["is_reference"]) & t["severity_idx"].isin([0, 2, 3]))].copy()
    lab["y"] = np.where(lab["is_reference"], 0,
                        (lab["severity_idx"] >= 2).astype(int))
    lab["w"] = condition_weights(lab)
    n_clean = int(lab["is_reference"].sum())
    print(f"[A] rows {len(lab)}  clean {n_clean}  "
          f"mild {int(((~lab['is_reference']) & (lab['y']==0)).sum())}  "
          f"severe {int((lab['y']==1).sum())}")
    assert len(lab) == 65520 and n_clean == 720

    events = sorted(lab["event_id"].unique())
    per_fold, decisions = [], []
    for held in events:
        tr, te = lab[lab["event_id"] != held], lab[lab["event_id"] == held]
        sc = StandardScaler().fit(tr[F3A])
        m = LogisticRegression(**LOGIT).fit(
            sc.transform(tr[F3A]), tr["y"], sample_weight=tr["w"])
        s_tr = m.predict_proba(sc.transform(tr[F3A]))[:, 1]
        s_te = m.predict_proba(sc.transform(te[F3A]))[:, 1]
        row = {"method": "F3a_logistic", "event_id": held,
               "auroc_all": roc_auc_score(te["y"], s_te),
               "auprc": average_precision_score(te["y"], s_te)}
        for fam in FAMS:
            mk = te["is_reference"] | (te["family"] == fam)
            row[f"auroc_{fam}"] = roc_auc_score(te.loc[mk, "y"],
                                                s_te[mk.to_numpy()])
        per_fold.append(row)
        thr = np.quantile(s_tr[tr["is_reference"].to_numpy()], 0.95)
        te_clean = te["is_reference"].to_numpy()
        decisions.append({
            "method": "F3a_logistic", "event_id": held,
            "n_clean": int(te_clean.sum()),
            "clean_fp": int((s_te[te_clean] > thr).sum()),
            "n_sev": int((te["y"] == 1).sum()),
            "sev_tp": int((s_te[(te["y"] == 1).to_numpy()] > thr).sum()),
            "n_mild": int(((~te_clean) & (te["y"] == 0)).sum()),
            "mild_fp": int((s_te[((~te_clean) & (te["y"] == 0)).to_numpy()]
                            > thr).sum())})
    return lab, pd.DataFrame(per_fold), pd.DataFrame(decisions)


def one_class_models():
    return {
        "iforest": lambda X: IsolationForest(
            n_estimators=500, max_samples=min(256, len(X)),
            random_state=SEED).fit(X),
        "ocsvm": lambda X: OneClassSVM(
            kernel="rbf", nu=0.05, gamma="scale").fit(X),
        "mcd": lambda X: MinCovDet(random_state=SEED).fit(X),
        "lof": lambda X: LocalOutlierFactor(
            n_neighbors=20, novelty=True).fit(X),
    }


def oc_score(name, model, X):
    if name == "mcd":
        return model.mahalanobis(X)
    return -model.score_samples(X)


def run_one_class(t: pd.DataFrame, lab: pd.DataFrame):
    events = sorted(lab["event_id"].unique())
    per_fold, decisions = [], []
    for held in events:
        tr_clean = lab[(lab["event_id"] != held) & lab["is_reference"]]
        te = lab[lab["event_id"] == held]
        sc = StandardScaler().fit(tr_clean[F3A])
        Xtr = sc.transform(tr_clean[F3A])
        Xte = sc.transform(te[F3A])
        for name, fit in one_class_models().items():
            model = fit(Xtr)
            s_tr = oc_score(name, model, Xtr)
            s_te = oc_score(name, model, Xte)
            row = {"method": name, "event_id": held,
                   "auroc_all": roc_auc_score(te["y"], s_te),
                   "auprc": average_precision_score(te["y"], s_te)}
            for fam in FAMS:
                mk = te["is_reference"] | (te["family"] == fam)
                row[f"auroc_{fam}"] = roc_auc_score(
                    te.loc[mk, "y"], s_te[mk.to_numpy()])
            per_fold.append(row)
            thr = np.quantile(s_tr, 0.95)
            te_clean = te["is_reference"].to_numpy()
            decisions.append({
                "method": name, "event_id": held,
                "n_clean": int(te_clean.sum()),
                "clean_fp": int((s_te[te_clean] > thr).sum()),
                "n_sev": int((te["y"] == 1).sum()),
                "sev_tp": int((s_te[(te["y"] == 1).to_numpy()] > thr).sum()),
                "n_mild": int(((~te_clean) & (te["y"] == 0)).sum()),
                "mild_fp": int((s_te[((~te_clean) & (te["y"] == 0)).to_numpy()]
                                > thr).sum())})
    return pd.DataFrame(per_fold), pd.DataFrame(decisions)


def run_severity_and_mainfit(t: pd.DataFrame):
    main = t[(~t["is_reference"])
             & t["severity_idx"].isin([0, 2, 3])].copy()
    main["y"] = (main["severity_idx"] >= 2).astype(int)
    cond = main.groupby(["event_id", "ref_id", "family",
                         "severity_idx"]).size()
    main["w"] = 1.0 / cond.iloc[0]

    events = sorted(t["event_id"].unique())
    fold_rows, coef_rows, sev_rows = [], [], []
    for held in events:
        tr = main[main["event_id"] != held]
        sc = StandardScaler().fit(tr[F3A])
        m = LogisticRegression(**LOGIT).fit(
            sc.transform(tr[F3A]), tr["y"], sample_weight=tr["w"])
        for f, c in zip(F3A, m.coef_[0]):
            coef_rows.append({"fold": held, "feature": f, "coef": c})
        te_main = main[main["event_id"] == held]
        s_main = m.predict_proba(sc.transform(te_main[F3A]))[:, 1]
        row = {"variant": "Full-9", "event_id": held,
               "auroc_all": roc_auc_score(te_main["y"], s_main)}
        for fam in FAMS:
            mk = (te_main["family"] == fam).to_numpy()
            row[f"auroc_{fam}"] = roc_auc_score(te_main["y"][mk],
                                                s_main[mk])
        fold_rows.append(row)
        te_all = t[t["event_id"] == held]
        s_all = m.predict_proba(
            StandardScaler().fit(tr[F3A]).transform(te_all[F3A]))[:, 1] \
            if False else m.predict_proba(sc.transform(te_all[F3A]))[:, 1]
        te_all = te_all.assign(risk=s_all)
        clean = te_all[te_all["is_reference"]]
        for _, r in clean.iterrows():
            sev_rows.append({"event_id": held, "ref_id": r["ref_id"],
                             "family": "clean", "lam": 0,
                             "risk": r["risk"]})
        corr = te_all[~te_all["is_reference"]]
        med = (corr.groupby(["ref_id", "family", "severity_idx"])["risk"]
               .median().reset_index())
        for _, r in med.iterrows():
            sev_rows.append({"event_id": held, "ref_id": r["ref_id"],
                             "family": r["family"],
                             "lam": int(r["severity_idx"]) + 1,
                             "risk": r["risk"]})
    fold = pd.DataFrame(fold_rows)
    mu_all = fold["auroc_all"].mean()
    mu_jit = fold["auroc_jitter"].mean()
    print(f"[anchor] Full-9 severe-vs-mild macro AUROC "
          f"all {mu_all:.3f} jitter {mu_jit:.3f}")
    assert np.isclose(mu_all, 0.665, atol=0.003), "anchor overall failed"
    assert np.isclose(mu_jit, 0.775, atol=0.003), "anchor jitter failed"
    return fold, pd.DataFrame(coef_rows), pd.DataFrame(sev_rows)


def severity_summaries(sev: pd.DataFrame):
    print("\n=== D: severity interpolation (per family) ===")
    wide = sev.pivot_table(index=["event_id", "ref_id"],
                           columns=["family", "lam"], values="risk")
    for fam in FAMS:
        rhos, place, mono = [], [], []
        for _, r in wide.iterrows():
            p0 = r.get(("clean", 0), np.nan)
            ps = [r.get((fam, k), np.nan) for k in range(1, 5)]
            if np.isnan(p0) or any(np.isnan(ps)):
                continue
            seq = [p0] + ps
            rhos.append(spearmanr(range(5), seq).statistic)
            place.append(ps[0] <= ps[1] <= ps[2])
            mono.append(all(seq[i] <= seq[i + 1] for i in range(4)))
        print(f"  {fam:>7}: median rho_sev {np.median(rhos):+.3f}   "
              f"lam2 placement {np.mean(place):.1%}   "
              f"full monotone {np.mean(mono):.1%}   (n={len(rhos)})")
    clean = sev[sev["lam"] == 0]["risk"]
    print(f"  clean audit: median {clean.median():.3f}  "
          f"IQR [{clean.quantile(.25):.3f},{clean.quantile(.75):.3f}]  "
          f"frac>0.5 {(clean>0.5).mean():.1%}  (n={len(clean)})")


def run_ablation(t: pd.DataFrame, scol):
    main = t[(~t["is_reference"])
             & t["severity_idx"].isin([0, 2, 3])].copy()
    main["y"] = (main["severity_idx"] >= 2).astype(int)
    cond = main.groupby(["event_id", "ref_id", "family",
                         "severity_idx"]).size()
    main["w"] = 1.0 / cond.iloc[0]
    variants = {"MST-Q": MSTQ, "Betti-5": BETTI}
    if scol:
        main["_s"] = main[scol]
        for q in MSTQ:
            main[f"raw_{q}"] = main[q] * main["_s"]
        variants["Raw-MST"] = [f"raw_{q}" for q in MSTQ]
    for j, b in enumerate(BETTI):
        variants[f"LOSO-{b.split('_')[1]}"] = [f for f in F3A if f != b]

    rows = []
    events = sorted(main["event_id"].unique())
    for name, cols in variants.items():
        for held in events:
            tr, te = main[main["event_id"] != held], main[main["event_id"] == held]
            sc = StandardScaler().fit(tr[cols])
            m = LogisticRegression(**LOGIT).fit(
                sc.transform(tr[cols]), tr["y"], sample_weight=tr["w"])
            s = m.predict_proba(sc.transform(te[cols]))[:, 1]
            row = {"variant": name, "event_id": held,
                   "auroc_all": roc_auc_score(te["y"], s)}
            for fam in FAMS:
                mk = (te["family"] == fam).to_numpy()
                row[f"auroc_{fam}"] = roc_auc_score(te["y"][mk], s[mk])
            rows.append(row)
    return pd.DataFrame(rows)


def run_family_transfer(t: pd.DataFrame):
    main = t[(~t["is_reference"])
             & t["severity_idx"].isin([0, 2, 3])].copy()
    main["y"] = (main["severity_idx"] >= 2).astype(int)
    cond = main.groupby(["event_id", "ref_id", "family",
                         "severity_idx"]).size()
    main["w"] = 1.0 / cond.iloc[0]
    rows = []
    events = sorted(main["event_id"].unique())
    for fam in FAMS:
        for held in events:
            tr = main[(main["event_id"] != held) & (main["family"] != fam)]
            te = main[(main["event_id"] == held) & (main["family"] == fam)]
            sc = StandardScaler().fit(tr[F3A])
            m = LogisticRegression(**LOGIT).fit(
                sc.transform(tr[F3A]), tr["y"], sample_weight=tr["w"])
            s = m.predict_proba(sc.transform(te[F3A]))[:, 1]
            rows.append({"held_family": fam, "event_id": held,
                         "auroc": roc_auc_score(te["y"], s)})
    return pd.DataFrame(rows)


def pooled_decisions(dec: pd.DataFrame):
    out = []
    for m, g in dec.groupby("method"):
        fpr = g["clean_fp"].sum() / g["n_clean"].sum()
        tpr = g["sev_tp"].sum() / g["n_sev"].sum()
        mild_fpr = g["mild_fp"].sum() / g["n_mild"].sum()
        neg = g["n_clean"].sum() + g["n_mild"].sum()
        fp = g["clean_fp"].sum() + g["mild_fp"].sum()
        bal = 0.5 * (tpr + (1 - fp / neg))
        out.append({"method": m, "clean_fpr": fpr, "mild_fpr": mild_fpr,
                    "severe_tpr": tpr, "bal_acc_at_t95": bal})
    return pd.DataFrame(out)


def main():
    t, scol, ncol = load()
    lab, opA, decA = run_operational(t)
    opB, decB = run_one_class(t, lab)
    op = pd.concat([opA, opB], ignore_index=True)
    dec = pd.concat([decA, decB], ignore_index=True)
    op.to_csv(D / "exp4_operational_metrics.csv", index=False)
    pooled = pooled_decisions(dec)
    pooled.to_csv(D / "exp4_operational_decisions.csv", index=False)

    print("\n=== A/B: operational task, event-macro means ===")
    for m, g in op.groupby("method"):
        print(f"  {m:>13}: all {g['auroc_all'].mean():.3f}  "
              f"rand {g['auroc_random'].mean():.3f}  "
              f"block {g['auroc_block'].mean():.3f}  "
              f"jit {g['auroc_jitter'].mean():.3f}  "
              f"auprc {g['auprc'].mean():.3f}")
    print(pooled.to_string(index=False,
                           float_format=lambda x: f"{x:.3f}"))

    fold, coefs, sev = run_severity_and_mainfit(t)
    coefs.to_csv(D / "exp4_coefficients.csv", index=False)
    sev.to_csv(D / "exp4_severity_scores.csv", index=False)
    severity_summaries(sev)

    abl = run_ablation(t, scol)
    full = fold.rename(columns={"variant": "variant"})
    abl = pd.concat([abl, full.assign(variant="Full-9")[abl.columns]],
                    ignore_index=True)
    abl.to_csv(D / "exp4_ablation.csv", index=False)
    print("\n=== E1/E2: ablation, event-macro means ===")
    for v, g in abl.groupby("variant"):
        print(f"  {v:>12}: all {g['auroc_all'].mean():.3f}  "
              f"jit {g['auroc_jitter'].mean():.3f}")

    ft = run_family_transfer(t)
    ft.to_csv(D / "exp4_family_transfer.csv", index=False)
    print("\n=== G: leave-one-family-out, event-macro means ===")
    for fam, g in ft.groupby("held_family"):
        print(f"  test on {fam:>7}: auroc {g['auroc'].mean():.3f}")

    print("\n[done] CSVs written to data/processed/x60/exp4_*")


if __name__ == "__main__":
    main()
