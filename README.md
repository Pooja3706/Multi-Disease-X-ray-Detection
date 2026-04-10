# Pneumonia, COVID-19, and Tuberculosis Detection from Chest X-rays

This project focuses on a practical healthcare AI problem: identifying major respiratory diseases from chest X-ray images.  
I built a multi-class PyTorch pipeline to classify **Pneumonia**, **COVID-19**, and **Tuberculosis**, compare strong CNN backbones, and generate Grad-CAM visual explanations that make predictions easier to interpret.

The goal is not only high accuracy, but also a workflow that is reproducible, explainable, and easy to present in interviews, resumes, and GitHub portfolios.

## Why This Project

Chest X-ray interpretation can be difficult and time-sensitive. A robust deep learning model can support clinicians by:

- quickly flagging likely disease patterns,
- providing a second opinion in screening workflows,
- and highlighting image regions that influenced the model decision.

This repository is designed as a full experiment pipeline, from data preparation to model comparison and explainability.

## What I Built

- **Multi-class disease classifier** for:
  - `COVID19`
  - `PNEUMONIA`
  - `TURBERCULOSIS`
- **Architecture comparison** across:
  - custom `cnn`
  - `resnet50`
  - `densenet121`
  - `efficientnet_b0`
- **Transfer learning** using ImageNet-pretrained weights for deep backbones.
- **Heavy data augmentation** to improve generalization.
- **Early stopping + checkpointing** to avoid overfitting and keep the best model.
- **Grad-CAM** heatmaps for clinician-facing model explanations.

## Dataset Description

Input archive used in this project: `archive (3).zip`

Original archive contains `train`, `val`, and `test` folders.  
The source dataset includes a `NORMAL` class, but this project intentionally filters to the three disease classes to align with the task statement.

### Important class-name note

In the dataset, the tuberculosis folder is spelled as `TURBERCULOSIS`.  
The training pipeline keeps this exact folder name for compatibility, but displays it as **TUBERCULOSIS** in logs and outputs.

### Prepared dataset structure

- `dataset/train/<class_name>/...`
- `dataset/val/<class_name>/...`
- `dataset/test/<class_name>/...`

## Repository Files

- `prepare_data.py` - extracts archive and prepares 3-class dataset.
- `train_compare.py` - trains models and exports benchmark results.
- `gradcam.py` - creates Grad-CAM overlays for trained checkpoints.
- `requirements.txt` - dependencies.
- `outputs/` - generated artifacts (created after training).

## Installation

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## How to Run

### 1) Prepare data

```powershell
python prepare_data.py --zip-path "archive (3).zip" --extract-dir raw_dataset --target-dir dataset
```

### 2) Train all models and compare

```powershell
python train_compare.py --data-root dataset --output-dir outputs --epochs 20 --batch-size 32
```

Default model list:

- `cnn`
- `resnet50`
- `densenet121`
- `efficientnet_b0`

### 3) Generate Grad-CAM explanation

```powershell
python gradcam.py --checkpoint outputs/densenet121_best.pt --image "dataset/test/COVID19/COVID19(460).jpg" --output outputs/gradcam_densenet121.png
```

## Output Artifacts

After training, the project saves:

- `outputs/*_best.pt` - best checkpoint per model (based on validation accuracy).
- `outputs/*_classification_report.json` - precision, recall, F1-score on test split.
- `outputs/model_comparison.csv` - final benchmark table (best for resume reporting).
- `outputs/model_comparison.json` - benchmark in JSON format.

## Training Strategy (Short Technical Overview)

- Input images are resized and normalized for ImageNet-based backbones.
- Augmentations include random resized crop, horizontal flip, rotation, affine shifts, and color jitter.
- Loss: cross-entropy with label smoothing.
- Optimizer: AdamW with cosine annealing LR schedule.
- Early stopping controlled with `--patience`.
- Best checkpoint selected by validation accuracy, then evaluated on test split.

## Runtime Expectations

Training time depends heavily on hardware.

- **CPU-only**: approximately **10-24+ hours** for all 4 models at 20 epochs.
- **Mid-range GPU (6-8 GB VRAM)**: typically **2-6 hours**.
- **High-end GPU**: often **under 2-3 hours**.

If you need faster iteration:

- train a single model first:
  - `python train_compare.py --data-root dataset --output-dir outputs --models densenet121 --epochs 20 --batch-size 32`
- run a quick smoke test:
  - `python train_compare.py --data-root dataset --output-dir outputs_smoke --models cnn --epochs 1 --batch-size 16 --num-workers 0`

## Suggested Resume Mapping

You can directly map this repository to points like:

- built a multi-class PyTorch chest X-ray classifier for Pneumonia, COVID-19, and Tuberculosis,
- compared CNN, ResNet50, DenseNet121, and EfficientNet,
- used transfer learning, heavy augmentation, and Grad-CAM for explainability.

Use `outputs/model_comparison.csv` for final top-1 test accuracy numbers.

## Reproducibility

- Fixed seed in training script: `torch.manual_seed(42)`.
- Deterministic checkpointing of best validation model.
- Full metrics exported per model for transparent comparison.
