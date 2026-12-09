import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve

from prepare_roi import read_cases
from train_staging import json_write, t_category


def scores_from(path, name):
    frame = read_cases(path)
    p = frame["prob_pos"].to_numpy(dtype=float)
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError(f"Invalid probabilities in {path}")
    return frame.rename(columns={"prob_pos": name})


def labels_for(frame, ref):
    frame = frame.copy()
    if ref is not None:
        if set(frame.pid) != set(ref.pid):
            raise ValueError("Reference labels and predictions have different patient IDs")
        if "pathologic_t" in frame:
            existing = t_category(frame["pathologic_t"])
            if not np.array_equal(existing, t_category(ref.set_index("pid").loc[frame.pid, "pathologic_t"])):
                raise ValueError("Inconsistent pathologic T categories")
        frame = frame.drop(columns=["pathologic_t"], errors="ignore").merge(ref, on="pid", validate="one_to_one")
    stages = t_category(frame["pathologic_t"])
    label = (stages >= 3).astype(int)
    if "label" in frame and not np.array_equal(frame.label, label):
        raise ValueError("Binary labels do not match pathologic T categories")
    return frame.assign(pathologic_t=stages, label=label)


def bootstrap(y, p, n, rng, q=None, stratified=False):
    groups = [np.flatnonzero(y == k) for k in (0, 1)]
    draws = np.empty(n)
    for b in range(n):
        if stratified:
            idx = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        else:
            idx = rng.integers(0, len(y), len(y))
            while len(np.unique(y[idx])) != 2:
                idx = rng.integers(0, len(y), len(y))
        draws[b] = roc_auc_score(y[idx], p[idx])
        if q is not None:
            draws[b] -= roc_auc_score(y[idx], q[idx])
    return np.quantile(draws, [0.025, 0.975]).tolist()


def operating_point(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    return {"accuracy": float(np.mean(y == pred)), "sensitivity": tp / (tp + fn),
            "specificity": tn / (tn + fp), "f1": float(f1_score(y, pred, zero_division=0)),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def summary(y, p):
    groups = np.minimum((10 * p).astype(int), 9)
    ece = 0.0
    for k in range(10):
        mask = groups == k
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return {"n": len(y), "auc": float(roc_auc_score(y, p)), "brier": float(np.mean((y - p) ** 2)),
            "ece": float(ece), **operating_point(y, p >= 0.5)}


def calibration(y, p):
    bins = np.array_split(np.argsort(p, kind="stable"), min(6, len(y)))
    return pd.DataFrame([{"n": len(idx), "mean_probability": p[idx].mean(),
                          "observed": y[idx].mean()} for idx in bins])


def decision_curve(y, p):
    rows = []
    for t in np.arange(0.01, 1, 0.01):
        positive = p >= t
        cost = t / (1 - t)
        rows.append({"threshold": t, "model": np.mean(positive & (y == 1)) - cost * np.mean(positive & (y == 0)),
                     "treat_all": y.mean() - cost * (1 - y.mean()), "treat_none": 0})
    return pd.DataFrame(rows)


def size_analysis(y, frame):
    import statsmodels.api as sm

    columns = ["box_volume_mm3", "box_z_mm", "box_max_inplane_mm"]
    measures = frame[columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(measures).all().all() or (measures <= 0).any().any():
        raise ValueError("Bounding-box metrics must be positive finite physical measurements")
    size = measures["box_volume_mm3"].to_numpy()
    if size.std() == 0:
        raise ValueError("Zero-variance box volume")
    size = (size - size.mean()) / size.std()
    score = frame["primary"].to_numpy()
    base = sm.GLM(y, np.column_stack((np.ones(len(y)), size)), family=sm.families.Binomial()).fit()
    joint = sm.GLM(y, np.column_stack((np.ones(len(y)), size, score)), family=sm.families.Binomial()).fit()
    if not base.converged or not joint.converged or joint.df_model - base.df_model != 1:
        raise ValueError("The size-plus-score likelihood ratio test is not estimable")
    statistic = max(0.0, 2 * (joint.llf - base.llf))
    return {"size_auc": {k: float(roc_auc_score(y, measures[k])) for k in columns},
            "lr_chi2": float(statistic), "lr_p": float(chi2.sf(statistic, 1))}


def evaluate(args):
    ref = read_cases(args.reference) if args.reference else None
    frame = labels_for(scores_from(args.primary, "primary"), ref)
    if args.geometry:
        columns = ["pid", "box_volume_mm3", "box_z_mm", "box_max_inplane_mm"]
        geom = read_cases(args.geometry)
        if set(frame.pid) != set(geom.pid):
            raise ValueError("ROI geometry and predictions must include the same patients")
        frame = frame.drop(columns=columns[1:], errors="ignore").merge(
            geom[columns], on="pid", validate="one_to_one"
        )
    if args.comparator:
        comp = scores_from(args.comparator, "comparator")
        if set(frame.pid) != set(comp.pid):
            raise ValueError("Paired predictions must include the same patients")
        if ref is None or "pathologic_t" in comp:
            comp_ref = labels_for(comp, ref).set_index("pid").loc[frame.pid]
            if not np.array_equal(comp_ref.pathologic_t, frame.pathologic_t):
                raise ValueError("Paired predictions must share reference labels")
        if args.cohort == "internal" and ("fold" not in comp or "fold" not in frame or
                not np.array_equal(comp.set_index("pid").loc[frame.pid, "fold"], frame.fold)):
            raise ValueError("Internal comparisons require matching held-out folds")
        frame = frame.merge(comp[["pid", "comparator"]], on="pid", validate="one_to_one")
    if args.exclude_t4:
        frame = frame.loc[frame.pathologic_t != 4]
    y = frame["label"].to_numpy(dtype=int)
    if set(y) != {0, 1}:
        raise ValueError("AUC requires both reference classes")
    p = frame["primary"].to_numpy(dtype=float)
    rng = np.random.default_rng(args.seed)
    result = {"primary": summary(y, p)}
    result["primary"]["auc_ci95"] = bootstrap(y, p, 5000, rng)
    if args.comparator:
        q = frame["comparator"].to_numpy(dtype=float)
        result["comparator"] = summary(y, q)
        result["comparator"]["auc_ci95"] = bootstrap(y, q, 5000, rng)
        stratified = args.cohort == "external"
        n = (5000 if args.exclude_t4 else 10000) if stratified else 4000
        result["paired_auc_difference"] = {
            "estimate": float(roc_auc_score(y, p) - roc_auc_score(y, q)),
            "ci95": bootstrap(y, p, n, rng, q=q, stratified=stratified),
            "resamples": n, "stratified": stratified,
        }
    for key in ("pred_youden", "pred_sensitivity_90"):
        if key in frame:
            pred = frame[key].to_numpy()
            if not np.isin(pred, (0, 1)).all():
                raise ValueError(f"Invalid locked decisions in {key}")
            result[key] = operating_point(y, pred)
    if args.size_analysis:
        result["incremental_value_over_box_volume"] = size_analysis(y, frame)
    args.output.mkdir(parents=True, exist_ok=False)
    for key in ("primary", "comparator") if args.comparator else ("primary",):
        score = frame[key].to_numpy(dtype=float)
        fpr, tpr, threshold = roc_curve(y, score, drop_intermediate=False)
        pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": threshold}).to_csv(
            args.output / f"{key}_roc.csv", index=False
        )
        calibration(y, score).to_csv(args.output / f"{key}_calibration.csv", index=False)
        decision_curve(y, score).to_csv(args.output / f"{key}_decision_curve.csv", index=False)
    subgroups = []
    for col in ("scanner", "field_strength"):
        if col not in frame:
            continue
        for value, subset in frame.groupby(col):
            label = subset.label.to_numpy()
            record = {"factor": col, "subgroup": value, "n": len(subset), "positives": int(label.sum())}
            if len(np.unique(label)) == 2:
                score = subset.primary.to_numpy(dtype=float)
                record.update({"auc": roc_auc_score(label, score)})
                record["auc_ci_low"], record["auc_ci_high"] = bootstrap(label, score, 5000, rng)
            subgroups.append(record)
    if subgroups:
        pd.DataFrame(subgroups).to_csv(args.output / "subgroup_auc.csv", index=False)
    json_write(args.output / "metrics.json", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--comparator", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--cohort", choices=("internal", "external"), required=True)
    parser.add_argument("--exclude-t4", action="store_true")
    parser.add_argument("--size-analysis", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
