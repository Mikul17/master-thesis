from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from numpy.typing import NDArray
from scipy.ndimage import rotate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data/raw/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
CASE_ID = "BraTS-GLI-00000-000"
MODALITY = "t1c"
SLICE_INDEX = 77
ANGLE_DEGREES = 20.0
NOISE_STD = 0.05
SEED = 42
OUT_DIR = PROJECT_ROOT / "results/figures/augmentations_final"
ZOOM_X = (110, 158)
ZOOM_Y = (170, 218)
ZOOM_WINDOW = (-0.5, 0.5)
LABEL_COLORS = ["#000000", "#3b82f6", "#22c55e", "#ef4444"]


def save_pair(
    image: NDArray[np.float32],
    segmentation: NDArray[np.uint8],
    display_support: NDArray[np.bool_],
    title: str,
    filename: str,
    window: tuple[float, float],
) -> None:
    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad("black")
    label_cmap = ListedColormap(LABEL_COLORS)
    label_norm = BoundaryNorm(np.arange(-0.5, 4.5), label_cmap.N)

    with plt.rc_context({"font.family": "DejaVu Serif", "font.size": 12}):
        fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.9), dpi=300)
        fig.subplots_adjust(left=0.025, right=0.975, bottom=0.14, top=0.81, wspace=0.06)
        fig.suptitle(title, y=0.96, fontsize=17)
        axes[0].imshow(
            np.ma.masked_where(~display_support, image),
            cmap=cmap,
            vmin=window[0],
            vmax=window[1],
            interpolation="nearest",
        )
        axes[1].imshow(
            segmentation,
            cmap=label_cmap,
            norm=label_norm,
            interpolation="nearest",
        )
        for ax, panel_title in zip(axes, ["T1CE", "Maska segmentacyjna"], strict=True):
            ax.set_title(panel_title, fontsize=14, pad=9)
            ax.set_axis_off()
        fig.legend(
            handles=[
                Patch(facecolor=LABEL_COLORS[1], label="NCR"),
                Patch(facecolor=LABEL_COLORS[2], label="ED"),
                Patch(facecolor=LABEL_COLORS[3], label="ET"),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.035),
            ncol=3,
            frameon=False,
            handlelength=1.1,
            columnspacing=2.5,
        )
        fig.savefig(OUT_DIR / filename, dpi=300, facecolor="white")
        plt.close(fig)


def save_noise_comparison(
    image: NDArray[np.float32],
    noisy_image: NDArray[np.float32],
    segmentation: NDArray[np.uint8],
) -> None:
    crop = np.s_[ZOOM_Y[0] : ZOOM_Y[1], ZOOM_X[0] : ZOOM_X[1]]
    label_cmap = ListedColormap(LABEL_COLORS)
    label_norm = BoundaryNorm(np.arange(-0.5, 4.5), label_cmap.N)
    with plt.rc_context({"font.family": "DejaVu Serif", "font.size": 12}):
        fig, axes = plt.subplots(1, 3, figsize=(12, 5.1), dpi=300)
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.23, top=0.81, wspace=0.07)
        fig.suptitle("Szum gaussowski — powiększenie fragmentu", y=0.96, fontsize=17)
        for ax, array in zip(axes[:2], [image[crop], noisy_image[crop]], strict=True):
            ax.imshow(
                array,
                cmap="gray",
                vmin=ZOOM_WINDOW[0],
                vmax=ZOOM_WINDOW[1],
                interpolation="nearest",
            )
        axes[2].imshow(
            segmentation[crop],
            cmap=label_cmap,
            norm=label_norm,
            interpolation="nearest",
        )
        for ax, title in zip(
            axes,
            ["Oryginał (T1CE)", "Szum: μ = 0, σ = 0,05", "Maska segmentacyjna"],
            strict=True,
        ):
            ax.set_title(title, fontsize=14, pad=9)
            ax.set_axis_off()
        fig.text(
            0.5,
            0.15,
            "Powiększenie 5× · fragment 48 × 48 px · wspólne okno: [−0,5; 0,5] (z-score)",
            ha="center",
            fontsize=11,
        )
        fig.legend(
            handles=[
                Patch(facecolor=LABEL_COLORS[1], label="NCR"),
                Patch(facecolor=LABEL_COLORS[2], label="ED"),
                Patch(facecolor=LABEL_COLORS[3], label="ET"),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.035),
            ncol=3,
            frameon=False,
            handlelength=1.1,
            columnspacing=2.5,
        )
        fig.savefig(
            OUT_DIR / "szum_gaussowski_porownanie_zoom.png", dpi=300, facecolor="white"
        )
        plt.close(fig)


def main() -> None:
    case_dir = DATA_ROOT / CASE_ID
    image_path = case_dir / f"{CASE_ID}-{MODALITY}.nii.gz"
    mask_path = case_dir / f"{CASE_ID}-seg.nii.gz"
    image_nii = nib.load(image_path)
    mask_nii = nib.load(mask_path)
    if image_nii.shape != mask_nii.shape or not np.allclose(
        image_nii.affine, mask_nii.affine
    ):
        raise ValueError("Image and segmentation geometry do not match.")
    if nib.aff2axcodes(image_nii.affine) != ("L", "P", "S"):
        raise ValueError("This display orientation expects BraTS LPS geometry.")

    volume = np.asarray(image_nii.dataobj, dtype=np.float32)
    seg_volume = np.asarray(mask_nii.dataobj, dtype=np.uint8)
    foreground = volume != 0
    mean = float(volume[foreground].mean(dtype=np.float64))
    std = float(volume[foreground].std(dtype=np.float64))
    if std <= 0:
        raise ValueError("Nonzero volume intensities must have positive variance.")
    normalized = np.zeros_like(volume)
    normalized[foreground] = (volume[foreground] - mean) / std
    if not np.all(normalized[~foreground] == 0):
        raise AssertionError("Normalization changed the zero background.")

    image = np.rot90(normalized[:, :, SLICE_INDEX]).copy()
    mask = np.rot90(seg_volume[:, :, SLICE_INDEX]).copy()
    support = np.rot90(foreground[:, :, SLICE_INDEX]).copy()
    if image.shape != (240, 240) or set(np.unique(mask)) != {0, 1, 2, 3}:
        raise ValueError("Expected a 240x240 slice with all three tumor subregions.")

    limits = np.percentile(normalized[foreground], [0.5, 99.5])
    window = (float(limits[0]), float(limits[1]))
    rotated_image = rotate(
        np.fliplr(image),
        ANGLE_DEGREES,
        reshape=False,
        order=1,
        mode="constant",
        cval=0,
        prefilter=False,
    )
    rotated_mask = rotate(
        np.fliplr(mask),
        ANGLE_DEGREES,
        reshape=False,
        order=0,
        mode="constant",
        cval=0,
        prefilter=False,
    )
    rotated_support = rotate(
        np.fliplr(support),
        ANGLE_DEGREES,
        reshape=False,
        order=0,
        mode="constant",
        cval=0,
        prefilter=False,
    )
    rng = np.random.default_rng(SEED)
    noise = rng.normal(0, NOISE_STD, image.shape).astype(np.float32)
    noisy_image = image + noise
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if rotated_image.shape != image.shape or rotated_mask.shape != mask.shape:
        raise AssertionError("Augmentation changed spatial dimensions.")
    if not set(np.unique(rotated_mask)).issubset({0, 1, 2, 3}):
        raise AssertionError("Augmentation introduced invalid mask labels.")
    save_pair(
        rotated_image,
        rotated_mask,
        rotated_support,
        "Odbicie lewo–prawo i obrót o +20°",
        "odbicie_i_obrot_20_stopni.png",
        window,
    )
    save_noise_comparison(image, noisy_image, mask)
    crop = np.s_[ZOOM_Y[0] : ZOOM_Y[1], ZOOM_X[0] : ZOOM_X[1]]
    arrays = {
        "original_image": image,
        "original_mask": mask,
        "noise": noise,
        "flipped_rotated_image": rotated_image,
        "flipped_rotated_mask": rotated_mask,
        "noisy_image": noisy_image,
        "noisy_mask": mask.copy(),
        "zoom_original": image[crop],
        "zoom_noisy": noisy_image[crop],
        "zoom_mask": mask[crop],
    }
    np.savez_compressed(OUT_DIR / "augmentation_arrays.npz", **arrays)
    print(f"Saved 2 figures to {OUT_DIR}")
    print(f"Noise: mean={noise.mean():.6f}, std={noise.std():.6f}")


if __name__ == "__main__":
    main()
