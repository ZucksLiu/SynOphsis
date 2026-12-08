<p align="center">
  <img src="assets/logo.png" width="720" alt="SynOphsis logo, from the grey eye to the colour eye">
</p>

<h2 align="center">SynOphsis: Unified Ophthalmic Image and Volume Generation<br>Across Modalities and Dimensions</h2>

<p align="center">
  Yuekai Xu<sup>1,*</sup> &nbsp; Zixuan Liu<sup>1,*,&dagger;</sup> &nbsp; Aaron Honjaya<sup>1</sup> &nbsp; Yue Wu<sup>2</sup> &nbsp; Linda Shapiro<sup>1</sup> &nbsp; Naoto Usuyama<sup>3</sup><br>
  Sheng Zhang<sup>3</sup> &nbsp; Guanghui Qin<sup>4</sup> &nbsp; Tristan Naumann<sup>3</sup> &nbsp; Aaron Lee<sup>5</sup> &nbsp; Hoifung Poon<sup>4</sup> &nbsp; Sheng Wang<sup>1,&dagger;</sup>
</p>

<p align="center">
  <sup>1</sup>Paul G. Allen School of Computer Science &amp; Engineering, University of Washington<br>
  <sup>2</sup>Department of Ophthalmology, University of Washington &nbsp; <sup>3</sup>Microsoft &nbsp; <sup>4</sup>Recursion<br>
  <sup>5</sup>Washington University in St. Louis<br>
  <sup>*</sup>Equal contribution &nbsp; <sup>&dagger;</sup>Corresponding authors &nbsp; ✉️ zucksliu@cs.washington.edu
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.10113"><img src="https://img.shields.io/badge/arXiv-2612.10113-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://zucksliu.github.io/SynOphsis-page/"><img src="https://img.shields.io/badge/Project%20page-SynOphsis-0f766e?logo=googlechrome&logoColor=white" alt="Project page"></a>
  <a href="https://huggingface.co/spaces/zucksliu/SynOphsis"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Hugging%20Face%20Space-ffd21e" alt="Demo"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey" alt="License"></a>
</p>

<p align="center">
  <img src="assets/teaser.gif" width="100%" alt="SynOphsis-XL generating a thin OCT volume with its infrared image, and a thick OCT and a thick OCTA volume each with its colour photograph; a scan line sweeps each en-face image and the B-scan below follows it">
</p>

## 🔥 News

- **2026-12**: first release of the code (model definition, sampling, evaluation and 2D-to-2D generation) and of a
  Hugging Face Space where anyone can run SynOphsis on their own data ([Usage](#-usage)). The model weights are not
  distributed; the Space runs them. The training code will follow with the peer-reviewed version of the paper.

## 📖 Introduction

SynOphsis is one diffusion transformer for ophthalmic imaging. A frozen 2D VAE (`stabilityai/sd-vae-ft-mse`) maps every
input into one latent space, encoding a volume three B-scans at a time, and shape-specific patch embedders place 2D images
and volumes on one token grid. A volume and its en-face image (the infrared image or colour photograph acquired with it)
form one self-attention sequence, so the model generates them together or generates either one from the other. The volumes
come in three protocols: thin OCT resampled to 60 B-scans, and thick OCT and OCTA with 240 B-scans. Training combines
velocity prediction with REPA alignment to frozen DINOv3 teachers. Each branch aligns to its own teacher, the en-face image
to the 2D teacher, and the volume's en-face projection to the 2D teacher of the en-face image (the cross-dimensional term).

**Highlights**

- 🧩 **Every modality, one model.** 2D images of fourteen modalities (eleven of them scored in the paper), thin OCT, thick
  OCT and OCTA volumes, trained together.
- 🔗 **2D and 3D in one sequence.** A volume and its en-face image are denoised together, unconditionally or from any part
  of either.
- 🎭 **Conditioning is a mask.** The middle, first or last B-scan, a few B-scans, the en-face image, or the en-face image
  with a few B-scans; the same weights generate the rest (`evaluate_cond.py`).
- 🔁 **2D-to-2D generation.** A fine-tune turns any subset of a set of co-registered 2D images (different devices,
  modalities, OCTA en-face layers) into the rest of the set (`generate_cross2d.py`).
- 🏷️ **Metadata and text.** Modality, laterality, field of view, region, manufacturer and device labels, and optional text.

## 📑 Contents

1. [Usage](#-usage)
2. [Installation](#-installation)
3. [Data](#-data)
4. [Training](#%EF%B8%8F-training)
5. [2D-to-2D generation](#-2d-to-2d-generation)
6. [Evaluation](#-evaluation)
7. [Tests](#-tests)
8. [Repository structure](#-repository-structure)
9. [License](#%EF%B8%8F-license)
10. [Citation](#-citation)

## 🚀 Usage

The model weights are not distributed. To use SynOphsis, run it on its Hugging Face Space (ZeroGPU): in the browser, or
from Python through the Space's API with `gradio_client`. Every generation mode is available both ways, with your own
images, volumes and text prompts.

- **Sign in.** Pass your Hugging Face token as `token` and as `oauth_token`. It is used only to look up your username
  and is not kept. Each call runs on your account's ZeroGPU quota.
- **Daily limits per account**, reset at 00:00 UTC: 30 2D calls and 15 3D calls.
- **Higher limits and research collaborations.** Please contact zucksliu@cs.washington.edu.

| endpoint | you give | you get | counted as |
|---|---|---|---|
| `/image_2d` | a modality, a text prompt | one 2D image | 2D |
| `/two_d_to_2d` | your infrared or colour photograph | the same eye on up to five other devices | 2D |
| `/joint` | thin or thick OCT / OCTA, device, eye, a text prompt | a volume and its en-face image, together | 3D |
| `/two_d_to_3d` | your en-face image | the volume under it | 3D |
| `/inpaint` | your volume, which of its slices are given (and its en-face image) | the rest of the volume | 3D |
| `/three_d_to_2d` | your volume | its en-face image | 3D |

```python
from gradio_client import Client, handle_file

c = Client("zucksliu/SynOphsis", token="hf_...", oauth_token="hf_...")   # the same token twice

# one 2D image
image, files, settings = c.predict("cfp", "", 1.0, 0, api_name="/image_2d")

# a thin OCT volume and its en-face image, generated together
enface, middle_bscan, files, settings = c.predict("thin", "heidelberg_spectralis_9x9", "R", "", 1.0, 0,
                                                  api_name="/joint")

# the volume under your own en-face image
_, middle_bscan, files, settings = c.predict(handle_file("my_ir.png"), "thin", "heidelberg_spectralis_9x9", "R",
                                             "", 1.0, 0, 1.0, api_name="/two_d_to_3d")
```

`c.view_api()` lists every endpoint with its parameters. Outputs are PNG images and NIfTI volumes with a settings file;
uploads are deleted after each call. The outputs are synthetic images from a research model, not for diagnosis or
treatment.

## 💿 Installation

```bash
conda create -n synophsis python=3.11 -y && conda activate synophsis
pip install -r requirements.txt
```

PyTorch 2.7. The text encoder (`microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext`) and the VAE are downloaded
from the Hugging Face Hub on first use (set `HF_HOME` to choose the cache).

**DINOv3 encoders.** The DINOv3-space metrics need DINOv3 ViT-L/16 checkpoints: one for 2D images (`--ckpt-path-2d`) and
one applied to groups of three B-scans (`--ckpt-path-3d`). Any checkpoint of these architectures (`models/dinov3/`) can be
passed; the metrics are defined relative to the encoder you choose.

## 📊 Data

Each modality has its own table; any subset can be used.

| Modality | Options | Table |
|---|---|---|
| Thin OCT (Heidelberg Spectralis DICOM) with its infrared en-face image | `--csv-path-3d`, `--base-path` | CSV with `filename` and `paired_Vol_IR_filename` (DICOM paths relative to `--base-path`), and optionally `image_laterality`, `fov`, `icd_desc`; see `data/thin_oct.py` |
| Thick OCT and OCTA ([AI-READI](https://aireadi.org)) with the colour photograph acquired with it | `--csv-path-thick-aireadi`, `--base-path-thick-aireadi` | the release's `retinal_octa/manifest_train.tsv`, and its `dataset/` directory as the base path; see `data/thick_aireadi.py` |
| 2D images | `--csv-path-2d`, `--data-root-2d` | CSV with `image_path` and `modality`, and optionally `laterality`, `fov`, `anatomic_region`, `manufacturer`, `device`, `text`; see `data/images_2d.py` |

With `--use-text`, prompts are built from the diagnosis columns (`icd_desc`, AI-READI `participants.tsv`, `text`).

## 🏋️ Training

The training code (joint training of SynOphsis-B and SynOphsis-XL, and the 2D-to-2D fine-tuning) will be released
with the peer-reviewed version of the paper. The paper's appendices give the model, optimisation and data settings.

## 🔁 2D-to-2D generation

A SynOphsis checkpoint fine-tuned on sets of co-registered 2D images of one eye and one retinal region (for example
photographs and IR images of several devices cropped to a common field of view, plus OCTA en-face layers of the same field)
generates any part of a set from the rest. Every image becomes 256 tokens of one sequence, so a set may hold any number of
images.

- **Table.** One row per image with `set_id`, `path` and `modality`, and optionally `device`, `manufacturer`, `laterality`,
  `fov`, `location`, `view` and `split` (`cross2d/data.py` documents the columns). Images are resized to 256 x 256.
- **Generation.** `generate_cross2d.py --run <run folder> --given <label pattern>` takes the matching images of each set as
  conditions and generates every other image of the set jointly. The run folder holds the fine-tune's `args.json` and
  `checkpoints/`.

## 📈 Evaluation

`evaluate_uncond.py` generates samples without conditions and reports FID for 2D images and FVD for thin and thick volumes,
each in a standard feature space (InceptionV3 / R3D-18, weights under `$TORCH_HOME`) and in the DINOv3 feature space of
`--ckpt-path-2d` / `--ckpt-path-3d`. `evaluate_cond.py` completes a volume from a partial observation (the middle, first
or last slice, three slices, the en-face image, or the en-face image with slices) and reports PSNR, SSIM and D-LPIPS
(DINOv3 feature distance) for the volume. When the en-face image is not given, it is generated with the volume and scored
the same way. Examples are in `scripts/eval_uncond.sh` and
`scripts/eval_cond.sh`; the defaults are the paper's sampling settings (SDE, 100 steps, cfg 1.0, seed 0). Both run on one
GPU or under `torchrun`.

## 🧪 Tests

```bash
python tests/test_smoke.py
```

Builds a randomly initialised SynOphsis-B and runs a forward and backward pass on random 2D, thin and thick inputs, draws a
2D sample, computes the metrics on random images, and generates from a synthetic image set with an untrained 2D-to-2D
model. It needs no checkpoint and no data (the VAE is downloaded once), and takes a few minutes on a CPU.

## 📁 Repository structure

| path | what |
|---|---|
| `dataset.py`, `data/` | the mixed dataset and collate function; thin OCT, AI-READI thick OCT/OCTA and 2D loaders |
| `models/synophsis.py` | the joint-token diffusion transformer (SiT backbone) |
| `models/dinov3/`, `models/text_encoder.py` | DINOv3 2D / 3D encoder architectures (REPA teachers, metric encoder), frozen text encoder |
| `samplers.py` | ODE / SDE samplers with inpainting |
| `generation.py`, `vae.py`, `utils.py` | model loading, VAE encode / decode, checkpoint and teacher loading |
| `evaluate_uncond.py`, `evaluate_cond.py` | unconditional (FID / FVD) and conditional (PSNR / SSIM / D-LPIPS) evaluation |
| `cross2d/`, `generate_cross2d.py` | 2D-to-2D generation |
| `scripts/` | evaluation examples |
| `tests/test_smoke.py` | smoke tests on random data |

## ⚖️ License

The code is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License
(CC BY-NC-SA 4.0, `LICENSE`); it may not be used for commercial purposes. `models/dinov3/` is under the DINOv3 License
(full text in `models/dinov3/LICENSE.md`), and the code derived from REPA keeps REPA's MIT notice; see `THIRD_PARTY_NOTICES.md`.

## 📝 Citation

```bibtex
@article{xu2026synophsis,
  title   = {SynOphsis: Unified Ophthalmic Image and Volume Generation Across Modalities and Dimensions},
  author  = {Xu, Yuekai and Liu, Zixuan and Honjaya, Aaron and Wu, Yue and
             Shapiro, Linda and Usuyama, Naoto and Zhang, Sheng and Qin, Guanghui and
             Naumann, Tristan and Lee, Aaron and Poon, Hoifung and Wang, Sheng},
  journal = {arXiv preprint arXiv:2612.10113},
  year    = {2026}
}
```

## 🙏 Acknowledgements

SynOphsis builds on [REPA](https://github.com/sihyun-yu/REPA), [SiT](https://github.com/willisma/SiT),
[DiT](https://github.com/facebookresearch/DiT), [DINOv3](https://github.com/facebookresearch/dinov3), the Stable Diffusion
VAE and PubMedBERT. The thick OCT/OCTA data loader is written for [AI-READI](https://aireadi.org).
