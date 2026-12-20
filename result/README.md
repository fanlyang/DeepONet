# C9-D training results

The C9-D smoother achieved a mean two-grid contraction factor of **0.0798** on Fourier mixtures and **0.0524** on Gaussian errors. Compared with damped Jacobi, these factors were **74.2%** and **85.2%** lower, respectively. These comparisons measure error reduction per step, not runtime.

## Training on the torus

The [training script](https://github.com/fanlyang/DeepONet/blob/9342973e9eeef2a9adaa752d10a3c9a209d8c601/python/train_linear_C9_L4.py) uses four 32 × 32 patches on level 4 (4,096 degrees of freedom), with a two-cell halo and a level 3 coarse space (1,024 degrees of freedom). The archived run used Adam with a learning rate of 0.0001 for 20 epochs. The lowest validation loss was **0.006316 at epoch 13**. The script restores the best checkpoint before testing.

![Training and validation losses on a logarithmic scale over 20 epochs](loss.svg)

## Test results

Each entry measures the fraction of the initial energy norm remaining after one smoothing step and coarse-grid correction. The coarse-only baseline skips smoothing. Lower values indicate stronger contraction. Training minimizes the mean **squared** contraction, while the table reports the contraction itself.

| Test errors | Smoother | Mean | 95th percentile | Maximum |
|---|---|---:|---:|---:|
| Fourier mixture | Coarse only | 0.7275 | 0.9150 | 0.9305 |
| Fourier mixture | Jacobi (ω = 2/3) | 0.3088 | 0.3545 | 0.3582 |
| Fourier mixture | **C9-D** | **0.0798** | **0.1047** | **0.1091** |
| Gaussian | Coarse only | 0.9196 | 0.9283 | 0.9294 |
| Gaussian | Jacobi (ω = 2/3) | 0.3534 | 0.3664 | 0.3690 |
| Gaussian | **C9-D** | **0.0524** | **0.0541** | **0.0557** |

The measured relative linearity defect was 4.51 × 10⁻¹⁶.

[Original training history](history.csv) · [Full test metrics](metrics.json)
