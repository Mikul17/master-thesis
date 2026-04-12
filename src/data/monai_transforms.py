from __future__ import annotations

from monai.transforms import (
    Compose,
    ConvertToMultiChannelBasedOnBratsClassesd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
)


def get_val_transforms() -> Compose:
    """Validation / test transforms (deterministic).

    Pipeline:
    1. Load NIfTI files
    2. Ensure channel-first layout  →  image (4,H,W,D), label (1,H,W,D)
    3. Per-channel z-score on non-zero voxels
    4. Convert BraTS labels {0,1,2,3} → 3 binary channels (WT, TC, ET)
    5. Cast to PyTorch tensors
    """
    return Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            ConvertToMultiChannelBasedOnBratsClassesd(keys=["label"]),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def get_train_transforms(
    roi_size: tuple[int, int, int] = (128, 128, 128),
) -> Compose:
    """Training transforms (stochastic augmentation).

    Adds random crop, flips, and intensity jitter on top of the
    validation pipeline.
    """
    return Compose(
        [
            # --- deterministic (same as val) ---
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            ConvertToMultiChannelBasedOnBratsClassesd(keys=["label"]),
            # --- stochastic augmentation ---
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=roi_size,
                pos=1,
                neg=1,
                num_samples=1,
            ),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.5),
            RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            EnsureTyped(keys=["image", "label"]),
        ]
    )
