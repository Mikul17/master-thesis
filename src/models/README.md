# Models

`UNet2D` is the baseline. `AttentionUNet2D` adds an additive spatial attention
gate to every encoder skip connection, conditioned on the current coarser
decoder features, before concatenation in the corresponding up block.

This is a 2D adaptation of the attention mechanism from
[Oktay et al., Attention U-Net (2018)](https://arxiv.org/abs/1804.03999),
using this project's U-Net backbone. It is not a reproduction of the paper's
complete experimental architecture or training protocol.

Each gate projects and downsamples the skip features with a stride-2 convolution,
adds a 1x1 projection of the decoder features, and applies ReLU, a 1x1 convolution
and sigmoid. The resulting single-channel spatial attention map is interpolated
to the skip resolution and multiplied into the original skip features.

Both models accept `(N, 4, H, W)` by default and return raw logits
`(N, 3, H, W)` for the existing Dice/BCE loss. Do not apply sigmoid before
passing predictions to `DiceBCELoss`. Channel counts, depth, base width and
bilinear/transposed-convolution upsampling are configurable. Odd image sizes
are supported; both spatial dimensions must be at least `2**depth`.
Training uses BatchNorm, which requires more than one value per channel at the
bottleneck (batch size times bottleneck height times bottleneck width > 1).

Run from the repository root with the `brats` environment active:

```sh
python main.py model=attention_unet2d training=quick_debug data.limit_cases=5 run_name=attention_unet2d_debug
python main.py model=attention_unet2d run_name=attention_unet2d_full
```

The existing training notebook can launch this model by adding
`model=attention_unet2d` and setting a corresponding `run_name` in its commands.
The default model remains `unet2d` for baseline comparisons. Train each model
separately; their checkpoints have different parameter sets.

Run the synthetic model checks without loading the dataset:

```sh
python -m unittest discover -s tests -v
```
