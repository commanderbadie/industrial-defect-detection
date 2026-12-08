# Portfolio and interview notes

This guide is a plain-language companion to the [project README](../README.md). It is designed to help explain what was built, what the evaluation shows, and where the evidence stops. Use the actual numbers below; do not describe the project as a production inspection system or as a general-purpose model.

## A short project introduction

> I built an industrial visual-inspection prototype that checks MVTec bottle, cable, wood, hazelnut, or grid images for unusual surface appearance. Each category has its own PatchCore model, trained from normal images rather than a list of known defects. It returns an anomaly score and a heatmap, and a category-specific validation-only threshold turns the score into a PASS or REVIEW suggestion. I wrapped it in a Streamlit interface and a local FastAPI service, and added SQLite history. I also trained a separate six-label CNN baseline on a metal-surface dataset; that is a different task and is not part of the MVTec application.

### The problem and model choice

Visual inspection can be repetitive, and a supervised detector needs labeled examples for the defects it should recognize. For the bottle experiment, the training split provides normal bottles, so PatchCore was a reasonable anomaly-detection experiment: it learns a reference for normal appearance and can flag deviations without assigning a defect name. It does **not** prove that every new kind of defect will be detected.

In this PatchCore setup, a pretrained ResNet-18 extracts features from `layer2` and `layer3` at a 128×128 model input. PatchCore keeps a representative coreset of normal training features as its memory bank. At inference, patch features are compared with that normal reference; deviations produce an image-level anomaly score and a spatial anomaly map. The UI resizes and blends the map into a heatmap overlay. A heatmap is a localization aid, not a pixel-perfect defect boundary.

## Data, split, and threshold

The detailed persisted evaluation below is for the MVTec AD **bottle** category. The app also supports separately trained cable, wood, hazelnut, and grid categories:

- 168 normal `bottle/train/good` images are used for fitting the normal reference.
- 41 normal training images are held out for validation/calibration.
- The image threshold is the maximum score among those 41 held-out normals: **9.238036**.
- Decisions use the strict rule `score > threshold`; an equal or lower score is normal/PASS.
- The final test split has 83 images: 20 good and 63 defective across `broken_large`, `broken_small`, and `contamination`.
- Test labels and masks were used for final evaluation only, not to choose the image threshold. The persisted pixel threshold is **8.643521** and is used in the reported pixel evaluation; the dashboard’s PASS/REVIEW status uses the image threshold.

MVTec AD is licensed CC BY-NC-SA 4.0, including a non-commercial restriction. Dataset files are not included. See the [README dataset and license section](../README.md#models-datasets-and-licenses) before using or sharing data.

## Results to present accurately

The persisted PatchCore report records image AUROC **0.9881**, precision **0.9839**, recall **0.9683**, and F1 **0.9760** on the 83-image test split. Pixel AUROC is **0.9662**, but pixel IoU is **0.3240** and Dice **0.4894**; this distinction matters because strong image-level ranking does not mean precise localization.

There were **1 false positive and 2 false negatives** at the validation-selected threshold:

- `bottle/test/good/019.png`: score **9.419545**, 0.181509 over threshold. The image has a reflective highlight along the glass base/rim; that is a plausible visual trigger, not a proven cause.
- `bottle/test/contamination/003.png`: score **9.034343**, 0.203693 below threshold.
- `bottle/test/contamination/019.png`: score **7.878572**, 1.359464 below threshold.

The contamination examples have low-contrast appearance near the glass edge, which is a possible explanation for their scores. No model or threshold changes were made from these test observations. Retuning on final test anomalies would leak test information; a change should instead be justified on new training/validation data and measured on a newly held-out test set.

Two real API-path examples were checked against the persisted test scores:

| Input | Score | Status |
|---|---:|---|
| `bottle/test/good/000.png` | 7.889694 | PASS |
| `bottle/test/broken_large/000.png` | 18.399988 | REVIEW |

Re-run scores for these examples and the three error samples matched the saved Step 9 scores within **1.3e-5**. The batch CPU report took **3.7295 s for 83 images (44.9 ms/image)**, including data loading/prediction collection. A separate single-image API call took about **13.72 s cold** (including model initialization) and **0.18–0.23 s warmed** in the same process. These are measurements from this local CPU environment, not a service-level latency guarantee.

### Keep the MSDD baseline separate

The Step 11 experiment uses the [MSDD metal-surface dataset](https://huggingface.co/datasets/rltjr/metal-surface-defect-v1), a CC BY 4.0 cleaned derivative attributed to Roboflow’s MSDD-Prompt-Learning v9. It has 1,195 train, 150 validation, and 150 test images. A `SmallDefectCNN` predicts six known image-level labels (Dark Spot, Fold, Oxidation, Porosity, Scratch, and Stain) from 96×96 inputs. It does not produce anomaly maps and is not served by the current app.

At a fixed sigmoid threshold of 0.5, the persisted test report gives macro-F1 **0.4979**, micro-F1 **0.4777**, exact-match accuracy **0.0933**, and binary cross-entropy loss **0.7926**. Epoch 4 was selected using validation macro-F1. These numbers measure six-label classification on MSDD; they must not be ranked against PatchCore’s MVTec anomaly metrics.

## Application and demo walkthrough

The current data path is:

1. Select a MVTec category, then upload an image or capture one webcam frame in Streamlit.
2. The webcam frame is converted from OpenCV BGR to RGB and the camera is released immediately.
3. Streamlit sends the image as a PNG to FastAPI. The API validates the format and size, then calls the shared PatchCore image preprocessing/inference function.
4. The API returns score, threshold-based decision, inference time, and heatmap; it records timestamp, category, score, and decision in SQLite. The History tab reads those records.

To rehearse the current UI, use the [README run instructions](../README.md#install-and-run) to start the API and Streamlit in separate terminals. If MVTec AD is downloaded locally, use `bottle/test/good/000.png` and `bottle/test/broken_large/000.png` as known examples. These were actually exercised through the API with the results above. No screenshot or video was captured for this project, and the camera path has only been tested with synthetic frames/mocked camera resources; do not claim a live hardware demo.

The API is for local development: it has no authentication, supports only the bottle, cable, wood, hazelnut, and grid checkpoints, accepts PNG/JPEG/BMP images up to 10 MiB and 40 megapixels, and stores metadata rather than images. The camera must be attached to the machine running Streamlit.

## Likely portfolio questions

**Why choose anomaly detection rather than a supervised defect classifier?**  
The bottle training setup has normal images for learning a reference, but this experiment does not rely on a labeled training set for every possible defect type. PatchCore therefore fits the novelty-detection question. It still needs representative normal data, and it can miss defects that look normal to its learned features.

**What does PatchCore’s memory bank do?**  
It stores a representative coreset of feature vectors from normal training patches. At inference, image patch features are compared with this reference; greater difference contributes to anomaly scores and the heatmap. The current model uses pretrained ResNet-18 feature layers `layer2` and `layer3`, input size 128×128, and a 1% coreset.

**How was the threshold picked without leaking test labels?**  
The maximum image score from 41 held-out normal training images was used as the persisted threshold. The final bottle test set was used once for reporting metrics, not for cutoff selection. The decision rule is strict `score > 9.238036`.

**Why is the pixel IoU lower than the image F1?**  
The model ranks anomalous images well on this test split, but precise spatial overlap is harder. The reported pixel IoU is 0.3240 and Dice is 0.4894. The overlay should be treated as an inspection aid, not a certified segmentation.

**What did the errors teach you?**  
The false positive is just above threshold and shows a bright glass-edge reflection. Both false negatives are contamination images below threshold, one only slightly. These examples point to appearance and data coverage as areas to investigate; they do not justify changing the threshold using test labels.

**How is the supervised model different?**  
The MSDD baseline is trained with image-level presence labels for six named metal defects. Each PatchCore category model uses a normal reference and returns an anomaly heatmap. They use different datasets and targets, so their metric values are not directly comparable.

**Was the webcam tested on a real camera, and is this production-ready?**  
No. Capture, color conversion, and resource release are tested with synthetic frames and mocked camera resources, but no physical camera was available. The API is local and unauthenticated, only supports bottle, and needs deployment hardening before it is exposed to a network.

**What would you improve next?**  
Test supported camera hardware under controlled lighting; add category-specific data and models only with suitable train/validation/test splits; improve contamination coverage and localization using new validation data; then evaluate on a fresh untouched test set. For deployment, add API authentication, operational monitoring, and a production-grade persistence strategy.

## Suggested project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit upload, webcam capture, API client, and history UI |
| `api.py` | FastAPI inference, input validation, timing, and SQLite history |
| `inspection.py` | Shared checkpoint loading, preprocessing, threshold, and PatchCore inference |
| `metrics/bottle_patchcore_metrics.json` | Persisted bottle evaluation metrics and threshold |
| `artifact_manifest.json` | Local checkpoint provenance and checksum; the checkpoint itself is not a Git deliverable |
| `tests/test_dashboard.py`, `tests/test_api.py` | UI client, synthetic webcam, API, upload-validation, and history tests |
