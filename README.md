# DWT-Mamba: A Spatially-Aware State Space Model for Medical Image Classification

[![DOI](https://img.shields.io/badge/DOI-10.1145%2F3774521.3774618-blue)](https://doi.org/10.1145/3774521.3774618)
[![ICVGIP '25](https://img.shields.io/badge/ICVGIP-2025-green)](https://doi.org/10.1145/3774521.3774618)

Official PyTorch implementation of **DWT-Mamba**, published in the
*Proceedings of the Sixteenth Indian Conference on Computer Vision, Graphics and Image Processing*
(**ICVGIP '25**), Mandi, Himachal Pradesh, India. ACM, New York, NY, USA, 2026. Article 91, 9 pages.

**Authors:** Moumita Dholey (IIT Kharagpur), Rosina Ahmed (Tata Medical Center, Kolkata),
Sanjoy Chatterjee (Tata Medical Center, Kolkata), Jayanta Mukhopadhyay (IIT Kharagpur)

**Paper (ACM Digital Library):** [https://doi.org/10.1145/3774521.3774618](https://doi.org/10.1145/3774521.3774618)

---

## Overview

DWT-Mamba combines the discrete wavelet transform (DWT) with selective state-space modelling (Mamba)
for medical image classification. On five MedMNIST v2 2D datasets it outperforms reference models
such as MedViT and ResNet, and it also generalises to a local PET/CT dataset.

1. **Multiscale frequency decomposition.** A Haar DWT splits each input image into four subbands
   (LL, LH, HL, HH), and each subband is min-max normalised.
2. **Hierarchical backbone with SpaSE-SSM blocks.** Each subband passes through its own four-stage
   branch. In every SpaSE-SSM block, half of the channels go through a convolutional branch and the
   other half through a cross-scan Mamba (a scan along each axis) followed by Squeeze-and-Excitation
   (SE) attention. The two halves are concatenated, channel-shuffled and added back to the input.
   Patch merging reduces resolution between stages.
3. **Multi-Branch Gated Shuffle Fusion (MB-GSF).** The four subband feature maps are gated per
   channel, concatenated, channel-shuffled, projected with a 1×1 convolution, added to the sum of
   the gated maps and layer-normalised.
4. **Latent feature encoder.** A lightweight three-layer convolutional encoder extracts a global
   representation from the original image in parallel.
5. **Classification head.** The fused and latent features are each projected to 256 dimensions,
   concatenated and classified by a linear layer.

See Figure 1 of the paper for the full architecture.

## Repository structure

```
DWT-Mamba/
├── ModelDWTMamba.py    # DWT-Mamba model (class ModelDWTMamba)
└── ModelTraining.py    # training, validation and test script
```

## Requirements

DWT-Mamba uses the [`mamba-ssm`](https://github.com/state-spaces/mamba) CUDA kernels, so an
NVIDIA GPU with a CUDA toolkit compatible with your PyTorch build is required.

```bash
pip install torch torchvision
pip install mamba-ssm causal-conv1d
pip install timm einops numpy "scikit-learn>=1.5" matplotlib tqdm tensorboard torchcam
```

### MedMamba dependency

The patch embedding, patch merging and channel-shuffle layers are imported from
[MedMamba](https://github.com/YubiaoYue/MedMamba). Clone it:

```bash
git clone https://github.com/YubiaoYue/MedMamba.git
```

then point the path near the top of `ModelDWTMamba.py` to your copy:

```python
# adjust this path to your MedMamba installation
sys.path.insert(0, '/path/to/MedMamba')
```

## Data preparation

The training script reads data with `torchvision.datasets.ImageFolder`, so each dataset must be
arranged as one folder per class:

```
<dataset>/
├── train/
│   ├── <class_1>/  *.png
│   └── <class_2>/  *.png
├── val/
│   ├── <class_1>/  *.png
│   └── <class_2>/  *.png
└── test/
    ├── <class_1>/  *.png
    └── <class_2>/  *.png
```

The paper evaluates five [MedMNIST v2](https://medmnist.com/) 2D datasets: BloodMNIST, DermaMNIST,
PneumoniaMNIST, RetinaMNIST and OrganCMNIST. They can be downloaded with the `medmnist` Python
package and saved as PNG images in the layout above, using the official train/val/test splits.
Images are converted to single-channel grayscale inside the training script.

The local PET/CT datasets from Tata Medical Center used in the paper are not part of this repository.

## Training and testing

`ModelTraining.py` trains the model, validates it after every epoch, and evaluates it on the test
set once training ends. Data folders and training settings are read from environment variables.
To run with the settings reported in the paper (Adam, learning rate 1e-4, batch size 16, up to 100
epochs with early stopping):

```bash
TRAIN_DIR=/path/to/BloodMNIST/train \
VAL_DIR=/path/to/BloodMNIST/val \
TEST_DIR=/path/to/BloodMNIST/test \
BATCH_SIZE=16 EPOCHS=100 LR=1e-4 WORKERS=8 \
python ModelTraining.py --m Blood
```

| Variable | Meaning | Default in the script |
|---|---|---|
| `TRAIN_DIR` | training folder | — (always set it) |
| `VAL_DIR` | validation folder | — (always set it) |
| `TEST_DIR` | test folder | — (always set it) |
| `BATCH_SIZE` | batch size | 2 |
| `EPOCHS` | maximum number of epochs | 2 |
| `LR` | learning rate | 1e-4 |
| `WORKERS` | data-loader workers (capped at 40) | number of CPU cores |

The `--m` argument is the run name. All outputs are written to `runs/Model<m>_experiment/`.

**Training details**

- **Input:** grayscale, resized to 448 × 448, normalised to [-1, 1].
- **Augmentation:** random resized crop and horizontal flip.
- **Optimiser:** Adam with weight decay 1e-4 and cross-entropy loss.
- **Learning rate:** ReduceLROnPlateau (factor 0.5, patience 5) together with cosine annealing.
- **Other:** mixed precision and gradient clipping (max norm 2.0).
- **Early stopping:** on validation loss, with patience 10 and min_delta 0.001.
- **Multiple GPUs:** used automatically through `nn.DataParallel`.
- **Testing:** after training stops, the model is evaluated on `TEST_DIR` with the weights it has
  at the final epoch. The test metrics and confusion matrix are printed and saved, and a t-SNE plot
  of the latent-encoder features of the test images is produced.

**Outputs** (in `runs/Model<m>_experiment/`)

| File | Contents |
|---|---|
| `Model-<m>.pth` | model weights (`state_dict`) |
| `training_log_Model<m>.csv` | per-epoch loss, accuracy, macro and per-class precision, recall, F1 and AUC |
| `val_final_report.txt` | best validation metrics and confusion matrix |
| `roc_epoch_<n>.png`, `pr_epoch_<n>.png` | per-epoch ROC and precision-recall curves (validation) |
| `epoch<n>_img<i>_gt<g>_pred<p>_cam.png` | Grad-CAM overlays for validation images |
| `test_results.csv` | test accuracy, macro AUC, precision, recall and F1, plus per-class values |
| `test_confusion_matrix.txt` | test confusion matrix (rows: true class, columns: predicted class) |
| `tsne_testset.png` | t-SNE plot of the latent-encoder features of the test images |
| TensorBoard event files | view with `tensorboard --logdir runs` |

`class_indices.json` (index → class name) is written to the working directory.

## Using the model

```python
import torch
from ModelDWTMamba import ModelDWTMamba

model = ModelDWTMamba(in_chans=1, num_classes=8).cuda().eval()
model.load_state_dict(torch.load("runs/ModelBlood_experiment/Model-Blood.pth"))

x = torch.randn(1, 1, 448, 448).cuda()   # grayscale image, normalised to [-1, 1]
with torch.no_grad():
    logits = model(x)
```

Default configuration: channel widths `[96, 192, 384, 768]`, depths `[2, 2, 4, 2]` per stage,
Mamba state dimension 16, SE reduction ratio 4.

## Results

Test-set results reported in the paper (Table 2):

| Dataset | Accuracy | AUC |
|---|---|---|
| BloodMNIST | 0.973 | 0.999 |
| DermaMNIST | 0.745 | 0.903 |
| PneumoniaMNIST | 0.958 | 0.989 |
| RetinaMNIST | 0.547 | 0.741 |
| OrganCMNIST | 0.918 | 0.996 |

## Citation

If you use this code, please cite the published paper (BibTeX as exported from the
[ACM Digital Library](https://doi.org/10.1145/3774521.3774618)):

```bibtex
@inproceedings{10.1145/3774521.3774618,
  author    = {Dholey, Moumita and Ahmed, Rosina and Chatterjee, Sanjoy and Mukhopadhyay, Jayanta},
  title     = {DWT-Mamba: A Spatially-Aware State Space Model for Medical Image Classification},
  year      = {2026},
  isbn      = {9798400719301},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  url       = {https://doi.org/10.1145/3774521.3774618},
  doi       = {10.1145/3774521.3774618},
  booktitle = {Proceedings of the Sixteen Indian Conference on Computer Vision, Graphics and Image Processing},
  articleno = {91},
  numpages  = {9},
  keywords  = {Medical Image Classification, State Space Models, Wavelet Transform, Deep Learning, Autoencoder},
  location  = {Mandi, Himachal Pradesh, India},
  series    = {ICVGIP '25}
}
```

## Acknowledgements

This work builds on **MedMamba** by Yubiao Yue and Zhenzhang Li
([https://github.com/YubiaoYue/MedMamba](https://github.com/YubiaoYue/MedMamba)).
The `PatchEmbed2D`, `PatchMerging2D` and `channel_shuffle` components are taken from the MedMamba
repository, and the SpaSE-SSM block extends MedMamba's `SS_Conv_SSM` design. We thank the authors
for making their code publicly available. If you use this repository, please also cite MedMamba:

```bibtex
@article{yue2024medmamba,
  title   = {MedMamba: Vision Mamba for Medical Image Classification},
  author  = {Yue, Yubiao and Li, Zhenzhang},
  journal = {arXiv preprint arXiv:2403.03849},
  year    = {2024}
}
```

We also thank the authors of [Mamba](https://github.com/state-spaces/mamba) (Gu and Dao, 2023),
whose selective state-space implementation is used in the cross-scan module;
CenterMamba (Zhang et al., 2025), whose spatial-spectral fusion design the MB-GSF module adapts; and
[MedMNIST](https://medmnist.com/) (Yang et al., 2023) for the benchmark datasets.
