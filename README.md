# Egyptian Currency Recognition

This project trains and runs a real-time Egyptian currency classifier from the folder dataset in `dataset/`.
It includes a `none` class so empty camera frames do not get forced into a fake banknote prediction.

## Current Model

Trained checkpoint:

```bash
runs/classify/currency-denomination-none-partial-n224/weights/best.pt
```

Measured on the prepared held-out test split:

- Top-1 accuracy: `97.8%`
- Top-5 accuracy: `100%`
- CPU inference speed reported by Ultralytics: about `6.9 ms/image`
- Classes: `1`, `5`, `10`, `20`, `50`, `100`, `200`, `none`
- Runtime no-banknote false accepts: `0/480` on generated held-out no-banknote crops
- The two user-provided no-banknote photos are classified as `none` and are not accepted as money

The current dataset is classification data: folders of images by denomination. This is the right algorithm when one note is mostly visible in the camera frame. For detecting several notes at once in a messy scene, the next step is a YOLO detection dataset with bounding boxes.

## Setup

```bash
cd "/Users/mac/Downloads/testing/currency model "
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train The Safer Real-Time Model

This is the CPU-friendly training command used for the current checkpoint. It starts from the safer `none` checkpoint, adds heavier no-banknote training, and generates partial banknote crops so half-visible notes are recognized more reliably.

```bash
python train_currency.py \
  --data dataset \
  --prepared-data prepared_datasets/denomination_none_partial \
  --model runs/classify/currency-denomination-none-n224/weights/best.pt \
  --epochs 5 \
  --imgsz 224 \
  --batch 128 \
  --patience 3 \
  --workers 0 \
  --device cpu \
  --freeze 9 \
  --name currency-denomination-none-partial-n224 \
  --negative-samples-per-image 720 \
  --partial-positive-samples-per-image 1
```

The script prepares a clean dataset at `prepared_datasets/denomination_none_partial/` before training:

- merges folders like `10` and `10 (new)` into the `10` denomination class
- merges folders like `20` and `20 (new)` into the `20` denomination class
- adds a `none` class from no-banknote source images
- adds partial crops of real banknotes for half-note recognition
- balances the training split by repeating minority-class images
- keeps the raw `dataset/` folder unchanged

## Train The Real-Time Detector Model

The stronger algorithm is a YOLO detector, not a full-frame classifier. The new `dataset/ahmed_raafat_dataset/` folder contains Pascal/VOC XML boxes, so the detector learns where the banknote is before deciding the denomination. This directly targets the 50-pound-vs-10/20 failure because the model no longer has to classify the whole room frame.

Prepare one combined detection dataset from the old classification folders, the new XML dataset, hard-case captures, and no-banknote negatives:

```bash
python train_currency_detector.py --prepare-only
```

Prepared dataset:

```bash
prepared_datasets/currency_detector_combined/currency_detector.yaml
```

Current combined split:

- train images: `10822`
- validation images: `1768`
- test images: `1099`
- boxed notes from `ahmed_raafat_dataset`: `19230`
- classes: `1`, `5`, `10`, `20`, `50`, `100`, `200`

For a practical local CPU transfer-learning run:

```bash
python train_currency_detector.py \
  --skip-prepare \
  --model yolov8n.pt \
  --epochs 8 \
  --imgsz 320 \
  --batch 16 \
  --patience 4 \
  --workers 0 \
  --device cpu \
  --freeze 10 \
  --name currency-detector-combined-n320-cpu
```

For the real final high-accuracy run, use a GPU:

```bash
python train_currency_detector.py \
  --skip-prepare \
  --model yolov8n.pt \
  --epochs 40 \
  --imgsz 416 \
  --batch 16 \
  --patience 10 \
  --workers 4 \
  --device 0 \
  --name currency-detector-combined-n416 \
  --export-onnx
```

On this Mac, `torch.backends.mps.is_available()` is `False`, so the full 40-epoch run is CPU-only and estimated around 45-50 minutes per epoch. That is why the GPU command is the correct final training path.

## Higher-Accuracy Training

Use this when you have a GPU or can leave the machine training for a long time:

```bash
python train_currency.py \
  --model yolov8s-cls.pt \
  --epochs 80 \
  --imgsz 384 \
  --batch 32 \
  --patience 15 \
  --device 0 \
  --name currency-denomination-s384 \
  --export-onnx
```

For maximum accuracy, try `yolov8m-cls.pt` at `384` or `448` image size on a GPU. On this local CPU, `yolov8s-cls.pt` at `384` was too slow for practical iteration.

## Run Real-Time Camera Detection

```bash
python realtime_currency.py \
  --model runs/classify/currency-denomination-none-partial-n224/weights/best.pt \
  --source 0 \
  --imgsz 224 \
  --conf 0.96 \
  --min-margin 0.65 \
  --stable_frames 12
```

Press `ESC` to exit. The script does not speak automatically by default. To enable Arabic automatic speech, pass `--auto-speak --voice Majed`; it still stays quiet for `none`, low-confidence, or low-margin frames.

## Run Automatic Arabic Banknote Speaker

Run:

```bash
python voice_currency_assistant.py \
  --model runs/classify/currency-denomination-none-partial-n224/weights/best.pt \
  --source 0 \
  --imgsz 224 \
  --conf 0.80 \
  --min-margin 0.30 \
  --speech-conf 0.94 \
  --speech-min-margin 0.55 \
  --vote-window 4 \
  --vote-min-count 3 \
  --voice Majed
```

This opens the camera, shows the detected label/confidence/margin on the camera window, and speaks only the detected amount in Arabic, for example `خمسين جنيه`. It stays silent when no banknote is accepted. Low-confidence or low-margin frames show only `Uncertain banknote`, without naming the wrong amount. After it speaks one denomination, it will not speak a different denomination until the camera sees no banknote for a few frames.

When using a trained detector checkpoint, run:

```bash
python voice_currency_assistant.py \
  --model runs/detect/currency-detector-combined-n416/weights/best.pt \
  --source 0 \
  --imgsz 416 \
  --conf 0.70 \
  --min-margin 0.0 \
  --speech-conf 0.82 \
  --speech-min-margin 0.0 \
  --vote-window 3 \
  --vote-min-count 2 \
  --voice Majed
```

Detector confidence is not the same as classifier confidence, so the detector command intentionally uses `--speech-min-margin 0.0`.

## Capture Real Camera Mistakes For Retraining

Do not train on screenshots of the app window because they include overlays, the desktop, and window borders. Capture raw camera frames instead:

```bash
python voice_currency_assistant.py \
  --model runs/classify/currency-denomination-none-partial-n224/weights/best.pt \
  --source 0 \
  --imgsz 224 \
  --capture-label 50 \
  --capture-limit 120 \
  --voice Majed
```

Hold the failing folded or half-visible 50-pound pose and slowly change distance, angle, lighting, and background. The frames are saved under `assets/hard_cases/50/`. The training script now automatically adds `assets/hard_cases/<denomination>/` to the training split.

After collecting hard cases, retrain with:

```bash
python train_currency.py \
  --data dataset \
  --prepared-data prepared_datasets/denomination_none_partial_hardcases \
  --model runs/classify/currency-denomination-none-partial-n224/weights/best.pt \
  --epochs 8 \
  --imgsz 224 \
  --batch 128 \
  --patience 4 \
  --workers 0 \
  --device cpu \
  --freeze 9 \
  --name currency-denomination-none-partial-hardcases-n224 \
  --negative-samples-per-image 720 \
  --partial-positive-samples-per-image 2
```

Optional voice-command mode can be enabled later with `--listen`, but it needs microphone dependencies:

```bash
pip install SpeechRecognition pyaudio
python voice_currency_assistant.py --listen --voice Majed
```

If you want typed commands instead of automatic detection, use:

```bash
python voice_currency_assistant.py --typed-only
```

Only `--typed-only` shows a `>` terminal prompt. If you want a small English camera overlay, add `--show-status`.

## Accuracy Notes

The final runtime gate was checked at `--conf 0.96 --min-margin 0.65`:

- exact no-money source photos: `0/2` accepted as money
- held-out generated no-money crops: `0/480` accepted as money
- held-out partial-note crops: `265/285` top-1 correct, `0` wrong accepted predictions

The remaining partial-note misses are mostly rejected as uncertain instead of spoken as the wrong denomination. The fastest path to higher real-world accuracy is adding raw camera hard cases for the denominations that fail, especially folded, blurred, tilted, hand-held, half-visible notes against real backgrounds.
