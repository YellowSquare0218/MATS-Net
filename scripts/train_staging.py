import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter, map_coordinates
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch.utils.data import DataLoader, Dataset

from matsnet import MULTIMODAL, T2_MODELS, VARIANTS, StagingModel, inputs, objective
from prepare_roi import SHAPE_XYZ, read_cases


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def t_category(values):
    stages = pd.to_numeric(values, errors="raise").to_numpy(dtype=float)
    if not np.isin(stages, (1, 2, 3, 4)).all():
        raise ValueError("pathologic_t must be coded as 1, 2, 3 or 4")
    return stages.astype(np.int64)


def node_categories(frame):
    if "positive_nodes" not in frame:
        return np.full(len(frame), -1, dtype=np.int64)
    raw = pd.to_numeric(frame["positive_nodes"], errors="raise").to_numpy(dtype=float)
    observed = raw[~np.isnan(raw)]
    if not np.isfinite(observed).all() or (observed < 0).any() or (observed != np.floor(observed)).any():
        raise ValueError("positive_nodes must contain non-negative integer counts or blank values")
    return np.select((np.isnan(raw), raw == 0, raw < 3), (-1, 0, 1), default=2).astype(np.int64)


def splits(y, groups, seed):
    if len(np.unique(groups)) == len(y):
        return StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y)
    return StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(y, y, groups)


def partitions(frame, labels, seed, saved=None):
    ids = frame["pid"].to_numpy()
    groups = frame["group_id"].to_numpy() if "group_id" in frame else ids
    if pd.isna(groups).any():
        raise ValueError("group_id cannot be missing when the column is present")
    if saved is None:
        folds = []
        for k, (outer_train, test) in enumerate(splits(labels, groups, seed), start=1):
            train, val = next(splits(labels[outer_train], groups[outer_train], seed + k))
            folds.append({"fold": k, "train": ids[outer_train[train]].tolist(),
                          "val": ids[outer_train[val]].tolist(), "test": ids[test].tolist()})
    else:
        folds = json.loads(saved.read_text(encoding="utf-8"))["folds"]
    if [f["fold"] for f in folds] != list(range(1, 6)):
        raise ValueError("Expected folds numbered one through five")
    positions = {pid: i for i, pid in enumerate(ids)}
    test_counts = np.zeros(len(ids), dtype=int)
    for fold in folds:
        keys = ("train", "val", "test")
        flat = [pid for key in keys for pid in fold[key]]
        if len(flat) != len(ids) or set(flat) != set(ids):
            raise ValueError("Each fold must partition the complete internal cohort without duplicates")
        indices = [np.array([positions[pid] for pid in fold[key]], dtype=int) for key in keys]
        group_counts = sum(len(set(groups[idx])) for idx in indices)
        if group_counts != len(set(groups)) or any(len(np.unique(labels[idx])) != 2 for idx in indices):
            raise ValueError("All subsets need both classes and disjoint patient groups")
        test_counts[indices[-1]] += 1
    if not (test_counts == 1).all():
        raise ValueError("Each patient must be in exactly one outer-test fold")
    return folds


def augmentation(volume):
    for axis in (1, 2):
        if np.random.random() < 0.5:
            volume = np.flip(volume, axis)
    if np.random.random() < 0.3:
        alpha, sigma = np.random.uniform(2, 5), np.random.uniform(1, 3)
        grid = np.indices(volume.shape, dtype=np.float32)
        for axis in range(3):
            noise = np.random.uniform(-1, 1, volume.shape).astype(np.float32)
            grid[axis] += alpha * gaussian_filter(noise, sigma, mode="reflect")
        volume = map_coordinates(volume, grid, order=1, mode="reflect", prefilter=False)
    if np.random.random() < 0.3:
        volume = volume + np.random.normal(0, 0.02, volume.shape).astype(np.float32)
    if np.random.random() < 0.3:
        volume = volume * np.random.uniform(0.90, 1.10)
    if np.random.random() < 0.2:
        volume = volume + np.random.uniform(-0.05, 0.05)
    return np.clip(volume, 0, 1).astype(np.float32, copy=False)


class Cases(Dataset):
    def __init__(self, paths, structured, stages=None, nodes=None, teacher=None, augment=False):
        self.paths = paths
        self.structured = structured
        self.stages = stages
        self.nodes = nodes
        self.teacher = teacher
        self.augment = augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        images = []
        for p in self.paths[i]:
            image = np.load(p, allow_pickle=False)
            if image.shape != SHAPE_XYZ[::-1] or image.dtype != np.float32 or not np.isfinite(image).all():
                raise ValueError(f"Invalid preprocessed MRI: {p}")
            images.append(augmentation(image) if self.augment else image)
        item = (torch.from_numpy(np.stack(images)), torch.from_numpy(self.structured[i]))
        if self.stages is None:
            return item
        return (*item, np.int64(self.stages[i] >= 3), self.stages[i] - 1, self.nodes[i], self.teacher[i])


def case_paths(index, frame, modalities):
    return [tuple(index.parent / name for name in row) for row in frame[list(modalities)].itertuples(index=False, name=None)]


def fit_structured(values):
    if not values.shape[1]:
        return {"median": [], "mean": [], "sd": []}
    masked = np.ma.masked_invalid(values)
    median = np.ma.median(masked, axis=0).filled(0)
    filled = np.where(np.isnan(values), median, values)
    sd = filled.std(axis=0)
    return {"median": median.tolist(), "mean": filled.mean(axis=0).tolist(),
            "sd": np.where(sd > 0, sd, 1).tolist()}


def transform(values, stats):
    filled = np.where(np.isnan(values), stats["median"], values)
    return ((filled - stats["mean"]) / stats["sd"]).astype(np.float32)


def teacher_targets(path, frame, labels, folds):
    source = pd.read_csv(path, dtype={"pid": str}, keep_default_na=False, float_precision="round_trip")
    if source["pid"].duplicated().any() or set(source["pid"]) != set(frame["pid"]):
        raise ValueError("Teacher OOF must contain exactly one record per internal patient")
    source = source.set_index("pid").loc[frame["pid"]]
    expected_folds = {pid: fold["fold"] for fold in folds for pid in fold["test"]}
    if not np.array_equal(source["fold"], frame["pid"].map(expected_folds)):
        raise ValueError("Teacher OOF folds must match student outer-test folds")
    if not np.array_equal(source["label"], labels):
        raise ValueError("Teacher labels must match the internal reference labels")
    scores = source["prob_pos"].to_numpy(dtype=np.float32)
    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Teacher probabilities must be finite and in [0, 1]")
    return scores


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    scores = []
    for image, structured, *_ in loader:
        logits, _ = model(image.to(device), structured.to(device))
        scores.append(logits.softmax(dim=1)[:, 1].cpu().numpy())
    scores = np.concatenate(scores).astype(np.float64)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite predicted probabilities")
    return scores


@torch.inference_mode()
def validation_accuracy(model, loader, device):
    model.eval()
    correct = 0
    for image, structured, labels, *_ in loader:
        logits, _ = model(image.to(device), structured.to(device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite validation logits")
        correct += (logits.argmax(dim=1).cpu() == labels).sum().item()
    return correct / len(loader.dataset)


def point_thresholds(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    finite = np.isfinite(thresholds)
    best = (tpr - fpr)[finite].max()
    youden = finite & np.isclose(tpr - fpr, best, atol=1e-12, rtol=0)
    sensitive = finite & (tpr >= 0.90)
    return {"youden": float(thresholds[youden].max()), "sensitivity_90": float(thresholds[sensitive].max())}


def train(args):
    frame = read_cases(args.index)
    stages = t_category(frame["pathologic_t"])
    labels = (stages >= 3).astype(np.int64)
    mods, features = inputs(args.variant)
    vals = frame[list(features)].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    if np.isinf(vals).any():
        raise ValueError("Structured inputs cannot contain infinite values")
    paths = case_paths(args.index, frame, mods)
    nodes = node_categories(frame)
    if args.variant in MULTIMODAL and args.variant not in ("without_nodal_head", "without_auxiliary_heads"):
        if not (nodes >= 0).any():
            raise ValueError("The nodal auxiliary head requires observed positive_nodes counts")
    folds = partitions(frame, labels, args.seed, args.partitions)
    distilled = args.variant == "distilled_t2"
    if distilled != (args.teacher_oof is not None):
        raise ValueError("--teacher-oof is required only for distilled_t2")
    soft = teacher_targets(args.teacher_oof, frame, labels, folds) if distilled else np.zeros(len(frame), dtype=np.float32)
    run_seed = args.seed + (100000 if args.variant == "separate_convnext_t2" else 0)
    args.output.mkdir(parents=True, exist_ok=False)
    json_write(args.output / "protocol.json", {
        "implementation": "manuscript_workflow", "variant": args.variant,
        "modalities": mods, "features": features, "seed": args.seed, "run_seed": run_seed,
        "index_sha256": hashlib.sha256(args.index.read_bytes()).hexdigest(),
        "teacher_oof_sha256": hashlib.sha256(args.teacher_oof.read_bytes()).hexdigest() if distilled else None,
        "epochs": args.epochs, "patience": 20, "batch_size": args.batch_size,
        "lr": 3e-4, "weight_decay": 1e-4, "checkpoint_metric": "validation_accuracy",
        "torch_version": str(torch.__version__), "folds": folds,
    })
    positions = {pid: i for i, pid in enumerate(frame["pid"])}
    output = frame[["pid", "pathologic_t"]].assign(label=labels, fold=0, prob_pos=np.nan)
    device = torch.device(args.device)
    for fold in folds:
        k = fold["fold"]
        seed_all(run_seed + k)
        train_idx, val_idx, test_idx = [np.array([positions[pid] for pid in fold[name]]) for name in ("train", "val", "test")]
        stats = fit_structured(vals[train_idx])

        def loader(idx, augmented=False):
            data = Cases([paths[i] for i in idx], transform(vals[idx], stats), stages[idx],
                         nodes[idx], soft[idx], augmented)
            return DataLoader(data, batch_size=args.batch_size, shuffle=augmented, num_workers=args.workers)

        train_loader = loader(train_idx, True)
        val_loader = loader(val_idx)
        model = StagingModel(args.variant).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        best, stale, history = -np.inf, 0, []
        checkpoint = args.output / f"fold_{k}.pt"
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.0
            for batch in train_loader:
                tensors = [tensor.to(device) for tensor in batch]
                optimizer.zero_grad(set_to_none=True)
                loss = objective(model, *tensors, epoch, distilled)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss in fold {k}, epoch {epoch}")
                loss.backward()
                optimizer.step()
                total += loss.item() * len(tensors[2])
            accuracy = validation_accuracy(model, val_loader, device)
            history.append({"epoch": epoch, "train_loss": total / len(train_idx), "val_accuracy": accuracy})
            print(f"fold={k} epoch={epoch} val_accuracy={accuracy:.4f}", flush=True)
            if accuracy > best:
                best, stale = accuracy, 0
                torch.save({"variant": args.variant, "fold": k, "state_dict": model.state_dict(),
                            "structured": stats, "epoch": epoch, "validation_accuracy": accuracy}, checkpoint)
            else:
                stale += 1
            scheduler.step()
            if stale >= 20:
                break
        pd.DataFrame(history).to_csv(args.output / f"fold_{k}_history.csv", index=False)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"])
        output.loc[test_idx, "prob_pos"] = predict(model, loader(test_idx), device)
        output.loc[test_idx, "fold"] = k
        del state, optimizer, scheduler, model
    output.to_csv(args.output / "oof.csv", index=False)
    scores = output["prob_pos"].to_numpy()
    result = {"oof_auc": float(roc_auc_score(labels, scores))}
    if distilled:
        result["thresholds"] = point_thresholds(labels, scores)
    json_write(args.output / "oof_summary.json", result)


def infer(args):
    protocol = json.loads((args.run / "protocol.json").read_text(encoding="utf-8"))
    variant = protocol["variant"]
    if variant not in T2_MODELS or [f["fold"] for f in protocol["folds"]] != list(range(1, 6)):
        raise ValueError("External inference requires a completed internal five-fold T2WI run")
    frame = read_cases(args.index)
    internal_ids = {pid for f in protocol["folds"] for pid in f["test"]}
    if not internal_ids.isdisjoint(frame["pid"]) or "pathologic_t" in frame:
        raise ValueError("Use a distinct external manifest prepared without reference labels")
    if "detector_threshold" not in frame or frame["detector_threshold"].nunique(dropna=False) != 1:
        raise ValueError("Use the index from prepare_roi.py --external")
    device = torch.device(args.device)
    mods, features = inputs(variant)
    loader = DataLoader(Cases(case_paths(args.index, frame, mods), np.empty((len(frame), len(features)), np.float32)),
                        batch_size=args.batch_size, num_workers=args.workers)
    model = StagingModel(variant).to(device)
    output = frame[["pid"]].copy()
    scores = []
    for k in range(1, 6):
        checkpoint = torch.load(args.run / f"fold_{k}.pt", map_location="cpu", weights_only=True)
        if checkpoint["fold"] != k or checkpoint["variant"] != variant:
            raise ValueError("Fold checkpoint does not match its internal training protocol")
        model.load_state_dict(checkpoint["state_dict"])
        scores.append(predict(model, loader, device))
        output[f"fold_{k}_prob_pos"] = scores[-1]
    output["prob_pos"] = np.mean(scores, axis=0)
    output["pred_0p5"] = (output["prob_pos"] >= 0.5).astype(int)
    if variant == "distilled_t2":
        summary = json.loads((args.run / "oof_summary.json").read_text(encoding="utf-8"))
        for name, threshold in summary["thresholds"].items():
            output[f"pred_{name}"] = (output["prob_pos"] >= threshold).astype(int)
    with args.output.open("x", newline="", encoding="utf-8") as file:
        output.to_csv(file, index=False)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--variant", choices=VARIANTS, default="matsnet")
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--epochs", type=int, choices=range(1, 81), default=80, metavar="1..80")
    fit.add_argument("--teacher-oof", type=Path)
    fit.add_argument("--partitions", type=Path)
    test = commands.add_parser("infer")
    test.add_argument("--run", type=Path, required=True)
    for sub in (fit, test):
        sub.add_argument("--index", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--batch-size", type=int, default=32)
        sub.add_argument("--workers", type=int, default=0)
        sub.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Invalid batch size or worker count")
    (train if args.command == "train" else infer)(args)


if __name__ == "__main__":
    main()
