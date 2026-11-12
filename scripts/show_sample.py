from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from numpy.typing import NDArray

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = (
    PROJECT_ROOT / "data" / "raw" / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)
CASE_ID = "BraTS-GLI-00000-000"
MODALITIES = ["t1n", "t1c", "t2w", "t2f"]


def load_volume(path: Path) -> NDArray[np.float32]:
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)


def animate_case(
    volumes: dict[str, NDArray[np.float32]],
    seg: NDArray[np.float32],
    case_id: str,
    out_path: Path,
    fps: int = 10,
) -> None:
    depth = volumes["t1c"].shape[2]
    vminmax = {
        name: (float(vol.min()), float(vol.max())) for name, vol in volumes.items()
    }

    fig, axes = plt.subplots(1, 5, figsize=(12, 3), dpi=72)
    images = []
    for ax, name in zip(axes[:4], MODALITIES, strict=True):
        vmin, vmax = vminmax[name]
        im = ax.imshow(
            np.rot90(volumes[name][:, :, 0]),
            cmap="gray",
            vmin=vmin,
            vmax=vmax,
            animated=True,
        )
        ax.set_title(name.upper())
        ax.axis("off")
        images.append(im)

    vmin, vmax = vminmax["t1c"]
    base_im = axes[4].imshow(
        np.rot90(volumes["t1c"][:, :, 0]),
        cmap="gray",
        vmin=vmin,
        vmax=vmax,
        animated=True,
    )
    seg_im = axes[4].imshow(
        np.ma.masked_where(np.rot90(seg[:, :, 0]) == 0, np.rot90(seg[:, :, 0])),
        cmap="jet",
        alpha=0.5,
        vmin=1,
        vmax=3,
        animated=True,
    )
    axes[4].set_title("T1C + segmentation\n(1=NCR, 2=ED, 3=ET)")
    axes[4].axis("off")

    suptitle = fig.suptitle(
        f"BraTS 2023 sample: {case_id} (slice z=0/{depth - 1})", fontsize=13
    )
    fig.tight_layout()

    def update(z: int) -> list:
        for im, name in zip(images, MODALITIES, strict=True):
            im.set_data(np.rot90(volumes[name][:, :, z]))
        base_im.set_data(np.rot90(volumes["t1c"][:, :, z]))
        seg_slice = np.rot90(seg[:, :, z])
        seg_im.set_data(np.ma.masked_where(seg_slice == 0, seg_slice))
        seg_im.set_alpha(0.5 if seg_slice.any() else 0.0)
        suptitle.set_text(f"BraTS 2023 sample: {case_id} (slice z={z}/{depth - 1})")
        return [*images, base_im, seg_im, suptitle]

    anim = FuncAnimation(fig, update, frames=depth, interval=1000 // fps, blit=False)
    anim.save(str(out_path), writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"Saved gif: {out_path}")


def save_sample_slice(
    volumes: dict[str, NDArray[np.float32]], seg: NDArray[np.float32], case_id: str
) -> None:
    modality = MODALITIES[0]
    z = volumes[modality].shape[2] // 2

    out_dir = PROJECT_ROOT / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    for ax, name in zip(axes[:4], MODALITIES, strict=True):
        image_slice = np.rot90(volumes[name][:, :, z])

        ax.imshow(image_slice, cmap="gray")
        ax.set_title(name.upper())
        ax.axis("off")

        modality_path = out_dir / f"sample_case_{name}.png"
        plt.imsave(modality_path, image_slice, cmap="gray")
        print(f"Saved image: {modality_path}")

    axes[4].imshow(np.rot90(volumes[modality][:, :, z]), cmap="gray")
    seg_slice = np.rot90(seg[:, :, z])
    masked = np.ma.masked_where(seg_slice == 0, seg_slice)
    axes[4].imshow(masked, cmap="jet", alpha=0.5, vmin=1, vmax=3)
    axes[4].set_title(f"{modality.upper()} + segmentation\n(1=NCR, 2=ED, 3=ET)")
    axes[4].axis("off")

    fig.suptitle(f"BraTS 2023 sample: {case_id} (slice z={z})", fontsize=13)
    fig.tight_layout()
    out_path = out_dir / "sample_case.png"
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def save_subregions_grid(
    volumes: dict[str, NDArray[np.float32]], seg: NDArray[np.float32]
) -> None:
    """Save all four MRI modalities with tumor subregion overlays."""
    z = seg.shape[2] // 2
    seg_slice = np.rot90(seg[:, :, z])
    masked = np.ma.masked_where(seg_slice == 0, seg_slice)

    fig, axes = plt.subplots(2, 2, figsize=(8, 8), layout="constrained")
    for ax, name in zip(axes.flat, MODALITIES, strict=True):
        ax.imshow(np.rot90(volumes[name][:, :, z]), cmap="gray")
        ax.imshow(masked, cmap="jet", alpha=0.5, vmin=1, vmax=3)
        ax.set_title(name.upper())
        ax.axis("off")

    fig.suptitle(
        "Podregiony guza mózgu na obrazach rezonansu magnetycznego w różnych sekwencjach",
        fontsize=12,
    )
    out_path = PROJECT_ROOT / "results" / "figures" / "sample_case_subregions.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=900, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def main() -> None:
    case_dir = DATA_ROOT / CASE_ID
    volumes = {m: load_volume(case_dir / f"{CASE_ID}-{m}.nii.gz") for m in MODALITIES}
    seg = load_volume(case_dir / f"{CASE_ID}-seg.nii.gz")

    print(
        f"Volume shape: {volumes['t1c'].shape}, seg labels: {sorted(np.unique(seg).astype(int).tolist())}"
    )

    save_sample_slice(volumes, seg, CASE_ID)
    save_subregions_grid(volumes, seg)

    gif_path = PROJECT_ROOT / "results" / "figures" / "sample_case.gif"
    animate_case(volumes, seg, CASE_ID, gif_path)


if __name__ == "__main__":
    main()
