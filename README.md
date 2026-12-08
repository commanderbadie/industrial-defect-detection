# Industrial Defect Detection

An experimental computer-vision project exploring two different industrial inspection tasks: unsupervised anomaly detection on supported MVTec AD categories, and supervised multi-label defect classification on the MSDD metal-surface dataset. The Streamlit application selects a separate PatchCore checkpoint and validation threshold for each supported MVTec category.

For an interview-ready walkthrough, methodology notes, demo script, and likely questions, see the [portfolio and interview guide](docs/portfolio-notes.md).

## Objectives and features

- Detect anomalies in supported MVTec categories using category-specific PatchCore references built from normal training images.
- Localize image regions with an anomaly heatmap and apply a threshold selected from held-out normal validation data.
- Inspect an uploaded image or capture one webcam frame in Streamlit.
- Run inference in-process on Streamlit Community Cloud or through the optional FastAPI service; API mode records timestamp, category, anomaly score, and PASS/REVIEW decision in SQLite.
- Preserve the separate MSDD supervised baseline as an experiment; it is not integrated into the bottle inspection application.

## Architecture

```mermaid
flowchart LR
    U[Image upload] --> UI[Streamlit UI]
    W[Webcam frame] --> UI
    UI -->|RGB PNG| API[FastAPI]
    API --> Decode[Validate and decode]
    Decode --> Core[Shared image preprocessing and inference]
    CKPT[ category PatchCore checkpoint ] --> Core
    MET[Persisted validation threshold] --> Decide[Score and decision]
    Core --> Decide
    Decide --> Heat[Heatmap and result]
    Heat --> API
    API --> UI
    API --> DB[(SQLite inspection history)]
    UI -->|GET history| API

    subgraph MSDDExperiment["Separate experiment"]
        MSDDData[MSDD labeled images] --> CNN[SmallDefectCNN]
        CNN --> Labels[Six image-level class outputs]
    end
```

The MVTec workflow is image-level anomaly detection plus a pixel anomaly map. The separate MSDD experiment is six-label image classification; it does not produce localization maps and is not exposed by the current API.

## Models, datasets, and licenses

| Experiment | Data and task | Model |
|---|---|---|
| MVTec anomaly detection | [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), bottle, cable, wood, hazelnut, grid, capsule, and carpet categories. Each model trains on normal images only, calibrates its image threshold on held-out normal training images, and evaluates on that category's `test` split. | A separate PatchCore checkpoint per category with pretrained ResNet-18, `layer2`/`layer3`, 128×128 input, and 1% coreset. These models flag anomalies without naming defect types. |
| Supervised baseline | [MSDD metal-surface dataset](https://huggingface.co/datasets/rltjr/metal-surface-defect-v1), pinned to revision `4ffb06a9c318b4cbfca4e5d66320a47fa70d68a5`. Uses official train/validation/test splits and image-level class-presence labels derived from polygon annotations. | `SmallDefectCNN`, 96×96 input, six-label multi-label classification. The baseline is a separate experiment, not part of the current application. |

MVTec AD is licensed [**CC BY-NC-SA 4.0**](https://creativecommons.org/licenses/by-nc-sa/4.0/): use is non-commercial, and redistribution must follow the license. Obtain the data from [MVTec](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and its download terms; do not commit or redistribute dataset images. The MSDD dataset card declares [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/) and attributes its source to [Roboflow Universe, MSDD-Prompt-Learning v9](https://universe.roboflow.com/msdd/msdd-prompt-learning-qjz4o/dataset/9); preserve attribution to both sources when redistributing derived data or results.

Dataset images are not included in this repository. The Step 11 baseline code, data, and weights also are not bundled in this worktree; the results below summarize its persisted experiment report. The category checkpoints used in this worktree are local artifacts, not source-controlled deliverables. Their provenance and SHA-256 hashes are recorded in [`artifact_manifest.json`](artifact_manifest.json); do not add model weights to commits.

## Technology stack

- Python 3.13
- PyTorch and Anomalib PatchCore
- Streamlit for the inspection interface
- FastAPI and Uvicorn for inference and history endpoints
- Browser-camera capture in Cloud mode and OpenCV for local API-mode capture
- SQLite for inspection metadata
- NumPy and Pillow for image and heatmap handling

Dependencies and compatible version ranges are in [`requirements.txt`](requirements.txt). Streamlit 1.66.1 or newer is required because earlier releases cap Pillow below 13, while Anomalib 2.9.0 requires Pillow 13 or newer.

## Deploy to Streamlit Community Cloud

Create a Community Cloud app for this repository's `main` branch with `app.py` as the entry point. In Advanced settings, select Python 3.13 to match the verified runtime. Community Cloud installs the dependencies from `requirements.txt`. After you have placed the bottle checkpoint in a private Hugging Face model repository, configure these values in the app's Secrets settings:

```toml
INSPECTION_MODE = "direct"
PATCHCORE_HF_REPO_ID = "your-account/private-patchcore"
PATCHCORE_HF_FILENAME = "models/bottle_patchcore.ckpt"
PATCHCORE_HF_REVISION = "main"
PATCHCORE_HF_TOKEN = "<read-only token>"
```

Keep the read-only token only in Community Cloud Secrets, never in Git. The app downloads the configured checkpoint into the runtime's Hugging Face cache and caches the loaded model. Pin `PATCHCORE_HF_REVISION` to a commit when you create the model repository for reproducible deployments. A local checkpoint path can instead be selected with `PATCHCORE_CHECKPOINT`. Model weights and dataset images are not stored in Git. Private hosting does not establish whether sharing a checkpoint complies with MVTec's non-commercial license; contact MVTec if unsure. Do not use a public release. The metrics path may be omitted when using the tracked bottle metrics. Other categories support `PATCHCORE_<CATEGORY>_HF_REPO_ID`, `PATCHCORE_<CATEGORY>_HF_FILENAME`, `PATCHCORE_<CATEGORY>_HF_REVISION`, `PATCHCORE_<CATEGORY>_CHECKPOINT`, and `PATCHCORE_<CATEGORY>_METRICS`. Thresholds come only from persisted validation metrics; a missing or invalid threshold displays an unclassified result and REVIEW.

Direct mode runs PatchCore in the Streamlit process and caches each loaded model. Image upload and browser-camera capture are supported. SQLite inspection history is only available in API mode; direct mode does not persist history. The existing API mode can be configured with `INSPECTION_MODE = "api"` and a reachable `INSPECTION_API_URL`; `localhost` on Community Cloud refers to the Cloud container, not the user's computer.

## PatchCore methodology and evaluation

The persisted bottle evaluation uses 168 normal training images and 41 held-out normal images for threshold calibration. The image threshold is the maximum held-out-normal score, `9.238036`; test labels were not used to select it. The final test report covers 83 images: 20 good and 63 defective. Defect masks are used for final pixel-level evaluation, not threshold selection.

| Test metric | Persisted result |
|---|---:|
| Image AUROC | 0.9881 |
| Image precision | 0.9839 |
| Image recall | 0.9683 |
| Image F1 | 0.9760 |
| Pixel AUROC (128×128 evaluation grid) | 0.9662 |
| Pixel IoU | 0.3240 |
| Pixel Dice | 0.4894 |
| Classification errors at validation threshold | 1 FP, 2 FN |

The source report records 3.7295 seconds for the batched CPU `Engine.predict` call over all 83 test images, or 0.0449 seconds/image. This includes data loading and prediction collection, and excludes training, validation, and artifact writing.

The Step 16 check re-ran the normal sample `bottle/test/good/000.png` (score 7.889694, PASS) and defective sample `bottle/test/broken_large/000.png` (score 18.399988, REVIEW) through the API. Their scores matched the saved Step 9 scores within `1.3e-5`. It also re-ran the three recorded error samples with the same decisions and scores within `1.3e-5`. API inference time includes image preprocessing and model loading on a cold first request: the measured cold call was 13.72 seconds; warmed single-image calls in the same process took 0.18–0.23 seconds. These are local CPU measurements, not production latency guarantees.

### Recorded error review

- **False positive:** `bottle/test/good/019.png`, score 9.419545 (0.181509 above threshold). The image has a bright reflective highlight along the glass base/rim. This is a plausible appearance-based trigger, not a confirmed cause.
- **False negatives:** `bottle/test/contamination/003.png`, score 9.034343 (0.203693 below threshold), and `bottle/test/contamination/019.png`, score 7.878572 (1.359464 below). Their low-contrast contamination near the glass edge is a plausible cause of weaker image-level scores, not a proven diagnosis.

No threshold or model changes were made: changing the cutoff to correct these test errors would tune against final test anomalies and invalidate the held-out validation policy.

## Separate MSDD supervised baseline

The Step 11 baseline uses the MSDD dataset for six-label image-level classification, not bottle anomaly detection. Its split contains 1,195 training, 150 validation, and 150 test images. The model was trained at 96×96 for up to eight CPU epochs; epoch 4 was selected using validation macro-F1. The test set was evaluated once at a fixed sigmoid threshold of 0.5.

| MSDD test metric | Persisted result |
|---|---:|
| Macro-F1 | 0.4979 |
| Micro-F1 | 0.4777 |
| Exact-match accuracy | 0.0933 |
| Binary cross-entropy loss | 0.7926 |

| Class | F1 | Positive test images |
|---|---:|---:|
| Dark Spot | 0.3571 | 41 |
| Fold | 0.3297 | 23 |
| Oxidation | 0.2727 | 12 |
| Porosity | 0.6481 | 46 |
| Scratch | 0.4298 | 47 |
| Stain | 0.9500 | 20 |

These are different datasets, label spaces, and tasks; their scores must not be ranked against one another. The MSDD result is a small-data baseline with uneven class performance and low exact-match accuracy; it does not establish performance on bottles or unseen defect classes.

## Step 14–16 behavior and limitations

- Uploads share the same RGB preprocessing and PatchCore inference in both modes. Community Cloud uses browser-camera capture; API mode retains one-frame OpenCV capture and releases camera resources on success and failure. Synthetic-frame tests pass, and a physical OpenCV camera frame was captured during local verification.
- The API is a local development service with no authentication. It accepts PNG, JPEG, or BMP uploads up to 10 MiB and 40 megapixels; SQLite stores inspection metadata, not images. Do not expose it directly to untrusted networks.
- The application selects among category-specific PatchCore models; a category cannot be inspected unless its checkpoint and validation metrics are available. The MSDD classifier is a separate offline baseline and is not served by this API.
- Pixel localization is weaker than image-level ranking (IoU 0.3240, Dice 0.4894); two contamination examples were false negatives. These results do not establish production performance.
- The MSDD baseline has limited test support and low exact-match accuracy. It does not produce localization maps.
- No genuine screenshots or video were captured for this README; sample evidence is reported as actual test image paths, scores, decisions, and persisted metrics instead.

## Future work

- Verify webcam operation on supported hardware and lighting conditions.
- Evaluate additional MVTec categories only after training/calibrating category-specific models.
- Improve contamination coverage and localization using new validation data, then evaluate on a newly held-out test set.
- Add authentication, deployment hardening, and a production database before exposing the API beyond local development.
- Improve MSDD multi-label performance using additional labeled examples and validation-led experiments.
