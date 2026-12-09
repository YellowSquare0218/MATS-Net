import argparse
from pathlib import Path

import joblib
import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from prepare_roi import BOUNDS, CLINICAL, MODALITIES, ROI, box_from_detector, native_roi, read_cases
from train_staging import json_write, partitions, t_category


BASELINES = ("clinical", "clinical_roi", "roi_coordinate", "radiomics", "radiomics_t2")
COORDINATES = tuple(f"{mod}_{axis}" for mod in MODALITIES for axis in BOUNDS)


def extract(args):
    import SimpleITK as sitk
    from radiomics.featureextractor import RadiomicsFeatureExtractor

    if args.external and not args.t2_only:
        raise ValueError("External radiomics uses T2WI only")
    settings = {"normalize": True, "removeOutliers": 3, "binWidth": 25}
    if args.t2_only:
        settings["normalizeScale"] = 100
    extractor = RadiomicsFeatureExtractor(**settings)
    extractor.disableAllFeatures()
    families = ("firstorder", "glcm", "glrlm", "glszm")
    if not args.t2_only:
        families += ("shape",)
    for family in families:
        extractor.enableFeatureClassByName(family)
    frame = read_cases(args.manifest)
    rows = []
    for case in frame.to_dict("records"):
        record = {"pid": case["pid"]}
        for mod in MODALITIES[:1] if args.t2_only else MODALITIES:
            path = args.manifest.parent / case[mod]
            source = nib.load(path)
            if args.external:
                box, _, _ = box_from_detector(case, args.manifest.parent, path, source)
            else:
                box = [case[f"{mod}_{name}"] for name in BOUNDS]
            crop, _ = native_roi(source, box, fractional=args.external)
            mask = (np.abs(crop) > 1e-8).astype(np.uint8)
            if mask.sum() < 8:
                raise ValueError(f"{case['pid']} {mod}: too few nonzero ROI voxels")
            image = sitk.GetImageFromArray(np.pad(crop.T, 1))
            label = sitk.GetImageFromArray(np.pad(mask.T, 1))
            if args.t2_only:
                image.SetSpacing(tuple(float(x) for x in source.header.get_zooms()[:3]))
            label.CopyInformation(image)
            features = extractor.execute(image, label)
            record.update({f"{mod}_{name}": float(value) for name, value in features.items()
                           if name.startswith("original_")})
        rows.append(record)
    write_csv(pd.DataFrame(rows), args.output)


def write_csv(frame, output):
    with output.open("x", newline="", encoding="utf-8") as file:
        frame.to_csv(file, index=False)


def features_for(frame, args):
    if args.variant.startswith("radiomics"):
        if not args.features:
            raise ValueError("Supply --features from extract-radiomics")
        features = read_cases(args.features).set_index("pid")
        if set(features.index) != set(frame["pid"]):
            raise ValueError("Radiomics and internal cohort IDs must match")
        names = tuple(name for name in features if "_original_" in name)
        if args.variant == "radiomics_t2":
            names = tuple(name for name in names if name.startswith("T2W_"))
        if not names:
            raise ValueError("No matching radiomics features")
        return features.loc[frame.pid, list(names)], names
    names = {"clinical": CLINICAL, "clinical_roi": CLINICAL + ROI, "roi_coordinate": COORDINATES}[args.variant]
    return frame[list(names)], names


def estimator(variant, seed):
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if variant == "clinical":
        return Pipeline(steps + [("classifier", GradientBoostingClassifier(
            random_state=seed, n_estimators=120, max_depth=2
        ))]), None
    steps.extend([("scale", StandardScaler()), ("classifier", LogisticRegression(
        penalty="elasticnet", l1_ratio=0.5, solver="saga", max_iter=12000,
        class_weight="balanced", random_state=seed
    ))])
    grid = {"classifier__C": [0.01, 0.03, 0.10, 0.30, 1, 3],
            "classifier__l1_ratio": [0, 0.25, 0.5, 0.75, 1]}
    if variant == "radiomics_t2":
        grid = {"classifier__C": [0.01, 0.1, 1], "classifier__l1_ratio": [0.1, 0.5, 0.9]}
    return Pipeline(steps), grid


def fit(args):
    frame = read_cases(args.index)
    y = (t_category(frame["pathologic_t"]) >= 3).astype(int)
    folds = partitions(frame, y, args.seed, args.partitions)
    raw, columns = features_for(frame, args)
    x = raw.apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if np.isinf(x).any():
        raise ValueError("Infinite feature values")
    model, grid = estimator(args.variant, args.seed)
    ids = frame.pid.to_numpy()
    groups = frame.group_id.to_numpy() if "group_id" in frame else ids
    output = frame[["pid", "pathologic_t"]].assign(label=y, fold=0, prob_pos=np.nan)
    selections, final_cv = [], []
    for f in folds:
        tr = np.flatnonzero(np.isin(ids, f["train"] + f["val"]))
        te = np.flatnonzero(np.isin(ids, f["test"]))
        final_cv.append((tr, te))
        if grid is None:
            fitted = model.fit(x[tr], y[tr])
        else:
            cls = StratifiedKFold if len(set(groups[tr])) == len(tr) else StratifiedGroupKFold
            inner = cls(4, shuffle=True, random_state=args.seed + f["fold"])
            inner = list(inner.split(x[tr], y[tr], groups[tr])) if cls is StratifiedGroupKFold else list(inner.split(x[tr], y[tr]))
            search = GridSearchCV(model, grid, scoring="roc_auc", cv=inner,
                                  n_jobs=args.jobs, error_score="raise")
            fitted = search.fit(x[tr], y[tr]).best_estimator_
            selections.append({"fold": f["fold"], **search.best_params_})
        output.loc[te, "prob_pos"] = fitted.predict_proba(x[te])[:, 1]
        output.loc[te, "fold"] = f["fold"]
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(output, args.output / "oof.csv")
    protocol = {"variant": args.variant, "columns": columns, "seed": args.seed,
                "folds": folds, "selections": selections}
    if args.variant == "radiomics_t2":
        search = GridSearchCV(model, grid, scoring="roc_auc", cv=final_cv, n_jobs=args.jobs, error_score="raise")
        search.fit(x, y)
        joblib.dump(search.best_estimator_, args.output / "internal_model.joblib")
        protocol["internal_fit"] = search.best_params_
    json_write(args.output / "protocol.json", protocol)


def infer(args):
    import json

    protocol = json.loads((args.run / "protocol.json").read_text(encoding="utf-8"))
    if protocol["variant"] != "radiomics_t2":
        raise ValueError("Only the locked T2WI radiomics model supports external inference")
    frame = read_cases(args.features)
    if set(frame.pid) & {pid for fold in protocol["folds"] for pid in fold["test"]}:
        raise ValueError("External inference IDs must be distinct from the internal cohort")
    x = frame[protocol["columns"]].to_numpy(dtype=float)
    model = joblib.load(args.run / "internal_model.joblib")
    write_csv(frame[["pid"]].assign(prob_pos=model.predict_proba(x)[:, 1]), args.output)


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    extract_parser = subs.add_parser("extract-radiomics")
    extract_parser.add_argument("--manifest", type=Path, required=True)
    extract_parser.add_argument("--t2-only", action="store_true")
    extract_parser.add_argument("--external", action="store_true")
    fit_parser = subs.add_parser("train")
    fit_parser.add_argument("--index", type=Path, required=True)
    fit_parser.add_argument("--variant", choices=BASELINES, required=True)
    fit_parser.add_argument("--partitions", type=Path)
    fit_parser.add_argument("--features", type=Path)
    fit_parser.add_argument("--seed", type=int, default=42)
    fit_parser.add_argument("--jobs", type=int, default=1)
    infer_parser = subs.add_parser("infer")
    infer_parser.add_argument("--features", type=Path, required=True)
    infer_parser.add_argument("--run", type=Path, required=True)
    for sub in (extract_parser, fit_parser, infer_parser):
        sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"extract-radiomics": extract, "train": fit, "infer": infer}[args.command](args)


if __name__ == "__main__":
    main()
