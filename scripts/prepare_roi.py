import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import zoom


MODALITIES = ("T2W", "DWI", "T1C", "T1W")
CLINICAL = ("sex", "age", "bmi", "height", "weight", "tumor_location", "tumor_length", "cea")
BOUNDS = ("x0", "y0", "z0", "x1", "y1", "z1")
DESCRIPTORS = ("source_max", *BOUNDS, "nx", "ny", "nz", "area_xy", "volume")
ROI = tuple(f"{mod}_{name}" for mod in MODALITIES for name in DESCRIPTORS)
SHAPE_XYZ = (64, 64, 16)


def read_cases(path):
    frame = pd.read_csv(path, dtype={"pid": str, "group_id": str}, keep_default_na=False, na_values=[""])
    if frame.empty or frame["pid"].isna().any() or frame["pid"].duplicated().any():
        raise ValueError("The manifest must contain one unique pid per patient")
    if not frame["pid"].str.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*").all():
        raise ValueError("Use de-identified alphanumeric patient IDs")
    return frame.sort_values("pid").reset_index(drop=True)


def box_from_detector(row, base, image_path, image):
    report = json.loads((base / row["detection_json"]).read_text(encoding="utf-8"))
    reported_image = Path(report["image_path"])
    if reported_image.name != image_path.name:
        raise ValueError(f"{row['pid']}: detector image filename mismatch")
    if "image_sha256" in report:
        with image_path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != report["image_sha256"]:
                raise ValueError(f"{row['pid']}: detector input file mismatch")
    if tuple(report["original_shape_xyz"]) != image.shape or not np.allclose(
        report["original_affine_xyz_to_ras_mm"], image.affine, rtol=0, atol=1e-4
    ):
        raise ValueError(f"{row['pid']}: detector image geometry mismatch")
    boxes = report["detections"]
    if not boxes:
        raise ValueError(f"{row['pid']}: no box passed the frozen detector threshold")
    choice = row.get("candidate_index")
    if pd.isna(choice):
        if len(boxes) != 1:
            raise ValueError(f"{row['pid']}: specify candidate_index after visual review")
        choice = 0
    if int(choice) != choice or not 0 <= int(choice) < len(boxes):
        raise ValueError(f"{row['pid']}: invalid candidate_index")
    detection = boxes[int(choice)]
    threshold = float(report["confidence_threshold"])
    if not 0 <= threshold <= float(detection["confidence"]) <= 1:
        raise ValueError(f"{row['pid']}: inconsistent detector threshold and confidence")
    return detection["box_xyzxyz_half_open"], int(choice), threshold


def native_roi(image, box, fractional=False):
    bounds = np.asarray(box, dtype=float)
    if bounds.shape != (6,) or not np.isfinite(bounds).all():
        raise ValueError("Expected six finite x0,y0,z0,x1,y1,z1 coordinates")
    shape = np.asarray(image.shape)
    if shape.size != 3:
        raise ValueError("Expected a three-dimensional native NIfTI")
    if fractional:
        lo = np.maximum(np.floor(bounds[:3]), 0).astype(int)
        hi = np.minimum(np.ceil(bounds[3:]), shape).astype(int)
    else:
        if not np.equal(bounds, np.floor(bounds)).all():
            raise ValueError("Internal box coordinates must be integer native voxel indices")
        lo, hi = bounds.reshape(2, 3).astype(int)
    if np.any(lo < 0) or np.any(hi > shape) or np.any(hi <= lo):
        raise ValueError(f"Invalid half-open ROI {lo.tolist()}:{hi.tolist()} for shape {image.shape}")
    volume = image.get_fdata(dtype=np.float32)
    if not np.isfinite(volume).all():
        raise ValueError("NIfTI contains non-finite intensities")
    lengths = hi - lo
    descriptors = (
        float(volume.max()), *lo.tolist(), *hi.tolist(), *lengths.tolist(),
        int(lengths[0] * lengths[1]), int(np.prod(lengths)),
    )
    return volume[tuple(slice(a, b) for a, b in zip(lo, hi))], descriptors


def crop_volume(image, box, fractional=False):
    roi, descriptors = native_roi(image, box, fractional)
    roi = zoom(roi, np.asarray(SHAPE_XYZ) / roi.shape, order=1, prefilter=False)
    roi -= roi.min()
    span = roi.max()
    if span > 0:
        roi /= span
    return np.ascontiguousarray(roi.transpose(2, 1, 0)), descriptors


def physical_size(image, features):
    unit = image.header.get_xyzt_units()[0]
    factor = {"meter": 1000, "mm": 1, "micron": 0.001}.get(unit)
    if factor is None:
        return {}
    axes = factor * image.affine[:3, :3]
    lengths = np.asarray(features[7:10])
    extents = np.linalg.norm(axes, axis=0) * lengths
    return {"box_volume_mm3": float(abs(np.linalg.det(axes)) * np.prod(lengths)),
            "box_z_mm": float(extents[2]), "box_max_inplane_mm": float(extents[:2].max())}


def prepare(manifest, output, external):
    frame = read_cases(manifest)
    modalities = MODALITIES[:1] if external else MODALITIES
    required = ["T2W", "detection_json"] if external else [
        "pathologic_t", *CLINICAL, *MODALITIES,
        *(f"{mod}_{key}" for mod in MODALITIES for key in BOUNDS),
    ]
    if missing := set(required) - set(frame):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if not external:
        for key in CLINICAL:
            frame[key] = pd.to_numeric(frame[key], errors="raise")
    rows = []
    output.mkdir(parents=True, exist_ok=False)
    for row in frame.to_dict("records"):
        meta = {"pid": row["pid"]}
        if not external:
            for key in ("pathologic_t", "positive_nodes", "group_id", *CLINICAL):
                if key in row:
                    meta[key] = row[key]
        for mod in modalities:
            path = manifest.parent / row[mod]
            image = nib.load(path)
            if external:
                box, choice, threshold = box_from_detector(row, manifest.parent, path, image)
                meta.update(candidate_index=choice, detector_threshold=threshold)
            else:
                box = [row[f"{mod}_{key}"] for key in BOUNDS]
            crop, features = crop_volume(image, box, fractional=external)
            if external:
                meta.update(physical_size(image, features))
            name = f"{row['pid']}_{mod}.npy"
            np.save(output / name, crop, allow_pickle=False)
            meta[mod] = name
            meta.update({f"{mod}_{key}": value for key, value in zip(DESCRIPTORS, features)})
        rows.append(meta)
    if external and len({row["detector_threshold"] for row in rows}) != 1:
        raise ValueError("External reports must share one frozen detector threshold")
    pd.DataFrame(rows).to_csv(output / "index.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    prepare(args.manifest, args.output, args.external)


if __name__ == "__main__":
    main()
