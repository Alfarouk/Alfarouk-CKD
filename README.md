# Kidney Segmentation Lab

Kidney Segmentation Lab supports two research workflows.

- **Swin Transformer V2 Tiny** segments kidney ultrasound images. The workbench
  extracts anatomical features from the mask, including foreground area, major
  and minor axes, and pixel counts per label.
- **ConvNeXt Tiny** classifies renal histopathology patches for sclerosis
  research. It returns two scores. The checkpoint does not establish which
  index corresponds to sclerosis.

The browser and CLI use the same inference and analysis code. The CLI exports
images and reports. The browser displays results and downloads JSON reports.
The Examples tab opens saved ultrasound and biopsy figures.

![Ultrasound and biopsy examples in the workbench](docs/images/workbench.jpg)

## Quick start

Use Python 3.12 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
ckd serve
```

Open **http://127.0.0.1:8782**. In Windows PowerShell, activate the environment
with `.\.venv\Scripts\Activate.ps1`. Stop the server with Ctrl+C.

The app opens with three saved output figures: an ultrasound scan with its
segmentation overlay and report, plus biopsy examples labelled Normal and
Sclerosed. Select a figure to see it in full, or open the full-size image.
These are saved examples; switching between them does not run a model.

![Saved biopsy patch and score chart](docs/images/biopsy-example.jpg)

**Run a model** and **Use your labels** show new results separately. Mask analysis
works with the core install. For inference, add the model dependencies and files:

```bash
python -m pip install -e '.[ml,test]'
ckd fetch-models --models-dir models
ckd serve --models-dir models
```

Downloads require the [GitHub CLI](https://cli.github.com/) and access to this
repository’s model release. The downloader uses the existing sign-in, checks each
SHA256 and preserves existing files. Model assets are pinned to release
`v1.1.0`, independently of the application version. No credentials or model
binaries are stored in Git.

## Run inference

In **Run a model**, choose a model, input profile and image. Each result keeps its
own model name and input settings, even when you change the next selection.
The downloaded report includes the weight hash, model configuration, input
settings and output. The workbench loads one model at a time.

| Model | Output | Input profiles |
| --- | --- | --- |
| Swin Transformer V2 Tiny | Four pixel-label IDs | Grayscale 256; grayscale 256 with CLAHE |
| ConvNeXt Tiny | Two output indices | RGB 224 or RGB 380 with ImageNet normalization; RGB 224 unit range |

```bash
ckd models --models-dir models
ckd run-model --id source-swin-four --profile source-training-256 \
  --image image.png --models-dir models --output results/swin
ckd run-model --id source-swin-four --profile source-clahe-256 \
  --image image.png --models-dir models --output results/swin-clahe
ckd run-model --id sclerosis-convnext --profile research-rgb-224 \
  --image image.png --models-dir models --output results/convnext
```

The two Swin profiles use different grayscale decoding and resize methods.
The CLAHE profile also changes local contrast. The ConvNeXt profiles
compare image sizes and normalization settings. The original classifier
training recipe and class order are undocumented. See the
[model card](docs/MODEL_CARD.md) before interpreting results.

If you have the checkpoint files listed in the registry, convert them locally:

```bash
ckd import-models --source-dir /path/to/checkpoints --models-dir models
```

Import accepts only files whose hashes match the registry. It loads tensors
with restricted loading, checks their names, shapes and finite values, then
writes safetensors files. It leaves the input files unchanged. To download
the two registered `.pth` files as well, run
`ckd fetch-models --models-dir models --include-originals`.

## Analyze masks and geometry

```bash
ckd demo --output results/demo
ckd analyze --image image.png --mask labels.png --output results/analysis
ckd analyze --image image.png --mask labels.png --spacing 0.25 0.30 --output results/calibrated
ckd analyze --image image.png --mask labels.png --label-schema source-four --output results/four-class
ckd check-data --manifest data/manifest.csv
ckd batch --manifest data/manifest.csv --output results/batch
```

Exports contain the image, JSON and, for segmentation, the mask and overlay.
Batch analysis also writes CSV. Spacing is **row mm/pixel, column mm/pixel**
for the input image. Without calibration, measurements stay in pixels. Volume
also requires an independently measured third dimension via `--depth-mm`.
Separate output folders are required for segmentation and classification.

## Train a five-label segmenter

```bash
ckd train --manifest data/manifest.csv --output checkpoints/experiment --epochs 10
ckd predict --model checkpoints/experiment/model.json --image image.png --output results/prediction
python -m pytest
```

The training pipeline preserves region IDs and uses five labels. It stays
separate from the four-output checkpoint, with its own model class, manifest,
result schema and legend. The code never relabels the four-output weights.

Use the [data guide](docs/DATA.md) to prepare patient-separated manifests.
Duplicate image content across splits is rejected. Training starts with random
weights unless `--pretrained-backbone microsoft/swinv2-tiny-patch4-window8-256`
is selected. That option downloads a backbone, not a trained kidney segmenter.
Focal loss and cross-entropy are available.

## Scope

The workbench is for research on image models and labelled regions. It does
not diagnose disease or assign stages. The checkpoint class meanings and
training-data identity are unverified, and index scores are not calibrated
disease probabilities. Assessing accuracy requires licensed labelled data and
independent evaluation. The generated CLI/test fixtures check software behavior only.

Read the [architecture](docs/ARCHITECTURE.md), [model card](docs/MODEL_CARD.md),
[data guide](docs/DATA.md), [test guide](docs/VERIFICATION.md) and
[attribution and use notes](docs/PROVENANCE.md).
