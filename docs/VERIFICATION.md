# Testing

```bash
python -m pip install -e '.[ml,test]'
python -m pytest
# Include checkpoint integration tests after fetching the assets:
CKD_MODEL_DIR="$PWD/models" python -m pytest
```

The tests check masks, calibration, empty regions and overlap calculations;
patient and image separation between splits; exports and CLI/HTTP behavior;
offline model architectures; and checkpoint import and download checks. They
also cover hash failures, input profiles and the two label schemas. A small
five-label model is trained, saved, loaded and used for prediction.

## Run the main flows

```bash
ckd fetch-models --models-dir models
ckd demo --output results/demo
ckd run-model --id source-swin-four --profile source-training-256 \
  --image results/demo/engineering-fixture.image.png --models-dir models --output results/swin-check
ckd run-model --id sclerosis-convnext --profile research-rgb-224 \
  --image results/demo/engineering-fixture.image.png --models-dir models --output results/classifier-check
ckd serve --models-dir models
```

In the browser, check the saved figures, mask upload and each model. Confirm the result’s
model name, input profile, four-class legend or two output indices, view controls
and JSON download. Changing the next selection must not relabel the current
result. Model controls lock during inference. An incomplete scale must show an
error while preserving the previous result.

## Test coverage

The offline tests check both model architectures on generated inputs. They
also verify that the CLI and HTTP inventory expose only the registered Swin
and ConvNeXt models. The frontend test checks that the model selector and
checkpoint count follow the inventory independently of the saved gallery.

Linux CI installs the dependencies and runs the suite without model assets.
Set `CKD_MODEL_DIR` to the directory containing both verified safetensors
files to run the additional integration checks. These exercise both Swin
profiles and all three ConvNeXt profiles over HTTP, plus a ConvNeXt CLI
export. Generated inputs check software behavior only.

`requirements.lock` records resolved versions. Install them, then install the
project with `pip install -e . --no-deps`. The UI-only install needs no PyTorch.
Dependency upgrades require the appropriate tests and model checks.

## Example gallery

Opening the app should show the saved ultrasound figure without calling the
generated-demo or inference endpoint. Each selector must show the full matching
figure and update its full-size link. Check all three examples on a narrow and
wide viewport. Switching to a model or mask analysis must keep saved figures
separate from computed results. The default page should not display generated
test imagery or source-figure diagnoses as a new result.
