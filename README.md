 Face2Anime GAN — Selfie to Anime Style Transfer

A custom Generative Adversarial Network (GAN) that converts human face photos into anime-style artwork using a U-Net-based generator, PatchGAN discriminator, and VGG19-based perceptual content loss.

---

 Table of Contents

- [Overview](#overview)
- [Demo](#demo)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Setup & Usage](#setup--usage)
- [Training](#training)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Results](#results)
- [References](#references)

---

 Overview

This project implements a **Face-to-Anime GAN** that performs unpaired image-to-image translation. Given a real human face image and an anime style reference, the model generates an anime-styled version of the input face.

Key highlights:
- **U-Net Generator** with encoder-decoder skip connections
- **PatchGAN Discriminator** for high-frequency realism
- **VGG19 Perceptual (Content) Loss** to preserve structural features
- **Instance Normalization** for stable training across diverse styles
- Trained on the [Selfie2Anime dataset from Kaggle](https://www.kaggle.com/datasets/arnaud58/selfie2anime?resource=download)

---

 Demo

| Human Face | Generated Anime |
|:---:|:---:|
| *(input selfie)* | *(anime output)* |

> Sample results are displayed during training every 200 steps via `show_generator_results()`.

---

 Architecture

 Generator (U-Net Style)

```
Input (128×128×3)
    ↓
Encoder: Conv2D + LeakyReLU + InstanceNorm  ×7
    ↓
Bottleneck (Conv2D)
    ↓
Decoder: Conv2DTranspose + ReLU + InstanceNorm + Skip Connections  ×7
    ↓
Output (128×128×3) — tanh activation
```

The generator accepts:
1. A **source face image** `(128, 128, 3)`
2. A **target anime style vector** extracted from VGG19 `(16, 16, 512)`

 Discriminator (PatchGAN)

```
Input (128×128×3)
    ↓
Conv2D + LeakyReLU + InstanceNorm  ×4
    ↓
Patch Output (8×8×1) — real/fake score per patch
 VGG19 Feature Extractor

Pre-trained VGG19 (frozen) extracts features from `block4_conv4` layer to compute perceptual content loss between the generated and target images.

---

 Dataset

**Selfie2Anime** dataset by [arnaud58 on Kaggle](https://www.kaggle.com/datasets/arnaud58/selfie2anime?resource=download)

| Split | Folder | Description |
|---|---|---|
| Train | `trainA/` | Human face selfies |
| Train | `trainB/` | Anime face images |
| Test | `testA/` | Human test images |
| Test | `testB/` | Anime test images |

> All images are resized to **128×128** and normalized to `[-1, 1]` during training.

---

 Requirements

```
tensorflow >= 2.x
tensorflow-addons
opencv-python (cv2)
numpy
matplotlib
tqdm
```

Install via pip:

```bash
pip install tensorflow tensorflow-addons opencv-python numpy matplotlib tqdm
```

---

 Setup & Usage

 1. Download the Dataset

Download from Kaggle:  
 https://www.kaggle.com/datasets/arnaud58/selfie2anime?resource=download

 2. Upload to Google Drive

Upload the unzipped dataset to your Google Drive. Update the `path` variable in the notebook to point to your dataset location:

```python
path = '/content/gdrive/MyDrive/YOUR_PATH/selfie2anime/'
```

 3. Mount Google Drive (in Colab)

```python
from google.colab import drive
drive.mount('/content/gdrive')
```

 4. Run the Notebook

Open `Generative_Adversarial_Network.ipynb` in Google Colab and run all cells sequentially.

---

 Training

The model is trained using the following configuration:

| Parameter | Value |
|---|---|
| Image Size | 128 × 128 |
| Batch Size | 1 |
| Epochs | 5 (configurable up to 500) |
| Steps per Epoch | 100 (configurable up to 3400) |
| Optimizer | Adam (lr=0.0002, β₁=0.5) |
| Discriminator Loss | MSE (PatchGAN) |
| Generator Loss | MSE + VGG Content Loss + Pixel Loss |

Loss Weights:

```python
face2anime_gan.compile(
    loss=['mse', custom_content_loss, custom_content_loss],
    loss_weights=[1, 1, 0.1]
)
```

Training loop summary:
1. Generate fake anime from human face + style features
2. Train discriminator on real and fake samples
3. Freeze discriminator, train generator via combined GAN loss
4. Save model weights every 200 steps

Model weights are saved at:
```
<path>/weights/model_<epoch>_<step>
```

---

 Project Structure

```
├── Generative_Adversarial_Network.ipynb   # Main training notebook
├── README.md
└── weights/                               # Saved model checkpoints (created during training)
```

---

How It Works

1. **Style Extraction:** A frozen VGG19 network extracts a style feature map `(16×16×512)` from the target anime image.
2. **Generation:** The U-Net generator takes the source face + VGG style features and produces a fake anime image.
3. **Discrimination:** The PatchGAN discriminator scores local patches of the image as real or fake.
4. **Losses:**
   - `Adversarial Loss` — pushes generated images to fool the discriminator
   - `Content Loss (VGG)` — preserves the structural/perceptual content of the face
   - `Pixel Loss` — ensures pixel-level similarity to the target domain

---

 Results

During training, visual results are displayed every 200 steps using `show_generator_results()`. This renders:
- A row of input human face images
- The corresponding generated anime versions

---

 References

- [Pix2Pix: Image-to-Image Translation with Conditional Adversarial Networks](https://arxiv.org/abs/1611.07004)
- [DiscoGAN: Learning to Discover Cross-Domain Relations](https://arxiv.org/abs/1703.05192)
- [Perceptual Losses for Real-Time Style Transfer (Johnson et al.)](https://arxiv.org/abs/1603.08155)
- [Instance Normalization (Ulyanov et al.)](https://arxiv.org/abs/1607.08022)
- [Selfie2Anime Dataset — Kaggle](https://www.kaggle.com/datasets/arnaud58/selfie2anime?resource=download)

---

## License

This project is open-source and available under the [MIT License](LICENSE).
