import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter

from matsnet import StagingModel, inputs
from prepare_roi import read_cases
from train_staging import Cases, case_paths, t_category, transform


PATCH = (4, 16, 16)
STRIDE = (2, 8, 8)


def patch_slices(shape):
    starts = [range(0, n - size + 1, step) for n, size, step in zip(shape, PATCH, STRIDE)]
    return [tuple(slice(x, x + size) for x, size in zip(origin, PATCH)) for origin in product(*starts)]


@torch.inference_mode()
def maps_for(model, image, structured, batch_size):
    logits, _ = model(image.unsqueeze(0), structured.unsqueeze(0))
    pred = int(logits.argmax(dim=1).item())
    margin = float(logits[0, pred] - logits[0, 1 - pred])
    windows = patch_slices(image.shape[1:])
    maps = np.zeros(image.shape, dtype=np.float32)
    counts = np.zeros(image.shape[1:], dtype=np.int32)
    for window in windows:
        counts[window] += 1
    for mod in range(len(image)):
        median = torch.quantile(image[mod].flatten(), 0.5)
        for offset in range(0, len(windows), batch_size):
            chunk = windows[offset:offset + batch_size]
            batch = image.unsqueeze(0).repeat(len(chunk), 1, 1, 1, 1)
            for i, window in enumerate(chunk):
                batch[(i, mod, *window)] = median
            z, _ = model(batch, structured.unsqueeze(0).expand(len(chunk), -1))
            delta = (margin - (z[:, pred] - z[:, 1 - pred])).cpu().numpy()
            for window, value in zip(chunk, delta):
                maps[(mod, *window)] += value
    return maps / counts, pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--pid", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    protocol = json.loads((args.run / "protocol.json").read_text(encoding="utf-8"))
    if protocol["variant"] != "matsnet":
        raise ValueError("Use the full MATS-Net OOF run")
    matches = [f["fold"] for f in protocol["folds"] if args.pid in f["test"]]
    if len(matches) != 1:
        raise ValueError("Patient must belong to exactly one OOF test fold")
    fold = matches[0]
    frame = read_cases(args.index)
    frame = frame.loc[frame.pid == args.pid]
    if len(frame) != 1:
        raise ValueError("Patient not found in prepared internal cohort")
    mods, cols = inputs("matsnet")
    state = torch.load(args.run / f"fold_{fold}.pt", weights_only=True, map_location="cpu")
    if state["fold"] != fold or state["variant"] != "matsnet":
        raise ValueError("Mismatched OOF checkpoint")
    values = frame[list(cols)].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    data = Cases(case_paths(args.index, frame, mods), transform(values, state["structured"]))
    image, structured = data[0]
    model = StagingModel("matsnet").to(args.device).eval()
    model.load_state_dict(state["state_dict"])
    maps, pred = maps_for(model, image.to(args.device), structured.to(args.device), args.batch_size)
    label = int(t_category(frame["pathologic_t"])[0] >= 3)
    smoothed = np.stack([gaussian_filter(item, sigma=1) for item in maps])
    scale = np.max(np.abs(smoothed), axis=(1, 2, 3), keepdims=True)
    display = smoothed / np.where(scale > 0, scale, 1)
    with args.output.open("xb") as file:
        np.savez_compressed(file, modalities=np.array(mods), margin_decrease=maps,
                            display=display, predicted_class=pred, reference_class=label, fold=fold)


if __name__ == "__main__":
    main()
