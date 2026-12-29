from pathlib import Path

import torch
from monai.inferers import sliding_window_inference

from src.training.loss import primary_logits

MODE_FOLDERS = {"2d": "2d", "2.5d": "2_5d", "3d": "3d"}
SEED_RUNS = {42: "run_1", 67: "run_2", 2133: "run_3"}


def checkpoint_path(project, mode, folders, seed, runs_root=None):
    legacy, spatial, _ = folders
    if mode not in MODE_FOLDERS or seed not in SEED_RUNS or (mode != "2d" and seed != 42):
        raise ValueError(f"Unsupported mode/seed: {mode}/{seed}")
    roots = [Path(runs_root)] if runs_root is not None else [project / "results/runs", project.parent / "results/runs"]
    if mode == "2d":
        suffix = Path(legacy) / SEED_RUNS[seed] / "ckpts/best.pt"
        candidates = [root / "2d" / suffix for root in roots]
        candidates += [root / suffix for root in roots]
    else:
        candidates = [root / MODE_FOLDERS[mode] / spatial / "best.pt" for root in roots]
        candidates += [root / MODE_FOLDERS[mode] / spatial / "ckpts/best.pt" for root in roots]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError("Checkpoint not found. Checked:\n" + "\n".join(map(str, candidates)))


def validate_spatial_config(cfg, mode, model_class):
    data = cfg["data"]
    expected_class = model_class.removesuffix("2D") + "3D" if mode == "3d" else model_class
    if mode not in MODE_FOLDERS or data.get("mode", "2d") != mode or cfg["model"]["_target_"].split(".")[-1] != expected_class:
        raise ValueError(f"Checkpoint does not match model class {expected_class} and mode {mode}.")
    if mode == "2.5d":
        width = data["context_slices"]
        if width < 1 or width % 2 == 0 or cfg["model"]["context_slices"] != width:
            raise ValueError("Invalid or inconsistent 2.5D context_slices.")
    if mode == "3d":
        patch = data.get("patch_size")
        if patch is None or len(patch) != 3 or any(n < 1 for n in patch):
            raise ValueError("3D checkpoint requires a valid patch_size.")
    return data


def _threshold(logits, expected_shape):
    if tuple(logits.shape) != tuple(expected_shape) or not torch.isfinite(logits).all():
        raise ValueError("Model outputs have invalid shape or contain NaN/Inf.")
    return (logits.sigmoid() > 0.5).cpu()


@torch.inference_mode()
def predict_slices(model, image, data_cfg, indices, device, batch_size=8):
    """Predict requested axial planes, returning CPU masks (N, 3, H, W).

    Images use (C, H, W, D). 2.5D concatenates neighbours slice-first,
    repeating edge slices. 3D reconstructs the whole volume using the
    checkpoint's patch size and the trainer's 25% window overlap.
    """
    if image.ndim != 4 or image.shape[0] != 4 or any(n < 1 for n in image.shape[1:]):
        raise ValueError("Expected a non-empty MRI volume (4, H, W, D).")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    indices = list(indices)
    if not indices or any(i < 0 or i >= image.shape[-1] for i in indices):
        raise ValueError("Slice indices must be inside the image volume.")
    mode = data_cfg.get("mode", "2d")
    if mode == "3d":
        volume = image.to(device, dtype=torch.float16).float().unsqueeze(0)
        logits = sliding_window_inference(volume, tuple(data_cfg["patch_size"]), 1, lambda x: primary_logits(model(x)), overlap=0.25)
        masks = _threshold(logits, (1, 3, *image.shape[1:]))[0]
        return masks[..., indices].movedim(-1, 0).contiguous()
    if mode not in ("2d", "2.5d"):
        raise ValueError(f"Unsupported mode: {mode}")
    width = data_cfg["context_slices"] if mode == "2.5d" else 1
    if width < 1 or width % 2 == 0:
        raise ValueError("context_slices must be positive and odd.")
    axial = image.movedim(-1, 0)
    offsets = torch.arange(width, device=axial.device) - width // 2
    predictions = []
    for centers in torch.tensor(indices, device=axial.device).split(batch_size):
        neighbours = (centers[:, None] + offsets).clamp(0, len(axial) - 1)
        batch = axial[neighbours].flatten(1, 2).to(device, dtype=torch.float16).float()
        logits = primary_logits(model(batch))
        predictions.append(_threshold(logits, (len(centers), 3, *image.shape[1:3])))
    return torch.cat(predictions)


def predict_volume(model, image, data_cfg, device, batch_size=8):
    return predict_slices(model, image, data_cfg, range(image.shape[-1]), device, batch_size).movedim(0, -1).contiguous()
