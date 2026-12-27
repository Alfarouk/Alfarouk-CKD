# Model card

Kidney Segmentation Lab runs the two image models below and measures labelled
regions. Their outputs support image-model research, not diagnosis or disease
staging.

| Model asset | Runtime | Output | Input contract |
| --- | --- | --- | --- |
| best_swinv2_kidney.pth | Swin Transformer V2 Tiny with five decoder blocks | Four pixel-label IDs | Grayscale 256 and grayscale 256/CLAHE profiles |
| kidney_sclerosis_convnext.pth | Transformers ConvNeXt Tiny | Two indices | Three explicit RGB research profiles |

The registry pins checkpoint and safetensors hashes. Inference uses the
safetensors assets in the registered GitHub release. The loader checks every
tensor name, shape and finite value. A matching state dictionary means the
weights fit the configured model. It does not identify
undocumented operations or class meanings, or establish clinical performance.

## Swin Transformer V2 Tiny for kidney ultrasound segmentation

The four-class configuration uses a 256 × 256 input, batch size 8 and learning
rate 0.0002. Its checkpoint records zero-based `epoch=40` and a plan of 50 epochs.
The stored `val_dice=0.8047522725330458` is historical metadata, not independently
reproduced accuracy. That metric includes background and scores a class absent
from both masks as 1. It cannot be directly compared with foreground macro Dice.

Two input profiles are available:

- `source-training-256`: Pillow grayscale, bicubic resize to 256 × 256 and /255.
- `source-clahe-256`: OpenCV grayscale, CLAHE (2.0, 8 × 8), linear resize to 256 × 256 and /255.

Changing the input profile can change a prediction. Neither profile identifies
the original dataset or its annotation rules. The four output IDs remain
neutral. Their anatomical meanings are unverified. Keep them separate from the five-label
training pipeline.

## ConvNeXt Tiny for renal histopathology

The classifier is intended for sclerosis research. Its checkpoint does not
record class names, output order, input recipe, dataset, split, training
history or accuracy. The workbench reports both indices without assigning
either one a clinical meaning.

The Transformers model uses stage depths [3, 3, 9, 3], hidden sizes
[96, 192, 384, 768], GELU and layer-normalization epsilon 1e-12. These are
explicit inference settings. Matching tensor shapes alone cannot confirm
the original training configuration.

The profiles are RGB 224/ImageNet normalization, RGB 380/ImageNet normalization
and RGB 224/unit range. Each report records the selected profile, raw logits and
softmax index scores. The training recipe is undocumented. Scores are not
calibrated clinical probabilities and cannot validate a profile or label meaning.
The workbench produces no cross-model ensemble or disease verdict.

## Five-label training

The separate training pipeline preserves all region IDs. Use patient-separated
manifests and a held-out test set. Each run records loss and foreground macro
Dice. A class absent from both masks is null and excluded from that average.
Generated samples test software behavior only.

Physical units require image calibration. Volume also requires a measured third
dimension. Scientific performance claims require labelled data, its annotation
and split history, and independent evaluation.

## References

- [PyTorch restricted serialization](https://docs.pytorch.org/docs/2.15/notes/serialization.html)
- [Transformers Swin V2](https://huggingface.co/docs/transformers/model_doc/swinv2)
- [Transformers ConvNeXt](https://huggingface.co/docs/transformers/model_doc/convnext)
- [kidneyUS annotation format and access terms](https://github.com/rsingla92/kidneyUS)

## Saved example figures

The Examples tab displays three saved output figures. Their printed labels,
scores and measurements belong to those figures. They are not new predictions
or validated reference measurements. The figures do not record a checkpoint
hash, input recipe or classifier index order, so they do not change the live
models' neutral output labels.

New inference results come from the selected model and input profile. Their
reports record the actual weights and settings. Physical measurements still
require a valid pixel scale and, for volume, an independently measured depth.
