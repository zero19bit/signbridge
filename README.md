# SignBridge

**Iranian Sign Language recognition — festival MVP**

SignBridge is an experimental webcam prototype for recognizing a limited vocabulary of Iranian Sign Language signs. It extracts MediaPipe landmarks, maps them into the 67-joint OpenPose layout used by ISLR101, and classifies short isolated-sign sequences with a temporal GRU.

This is a research/demo prototype, not a validated general-purpose or continuous conversation interpreter.

## Current pipeline

- Browser webcam capture and MediaPipe hand/pose extraction.
- 67-joint feature adapter: BODY_25 + left hand + right hand.
- FastAPI WebSocket stream for live inference.
- Dataset download and training pipeline for ISLR101 (101 isolated signs).
- Consent-based local sample collection for later adaptation.
- Live Persian captions and optional browser text-to-speech.

## Train from ISLR101

The repository provides an optional downloader for the ISLR101 pose arrays referenced by the dataset authors. The dataset paper describes 101 isolated signs and 10 signers. The repository's label/name metadata provides the class order used by the Persian label map.

### 1. Install training dependencies

Use the API virtual environment already created for this project:

```bash
cd ~/signbridge/apps/api
source .venv/bin/activate
cd ../..
pip install -r ml/requirements.txt
```

### 2. Download and train with one command

From the repository root, with the API virtual environment active:

```bash
bash scripts/train_islr101.sh
```

The script downloads the train/test pose arrays if they are missing, checks the required dependencies, trains the model, evaluates it, and saves `ml/models/signbridge.pt`. The raw dataset is not committed to Git.

Optional settings:

```bash
EPOCHS=40 BATCH_SIZE=16 bash scripts/train_islr101.sh
```

The training script:
- checks the dataset tensor layout;
- converts each sequence to the same 67-joint, 201-feature representation used by the live camera;
- trains a bidirectional GRU;
- creates a stratified validation split from the official training partition;
- evaluates once on the provided official test partition;
- saves `ml/models/signbridge.pt`.

### 4. Restart the API

Stop the running API with Ctrl+C and restart it so the checkpoint is loaded:

```bash
cd apps/api
uvicorn signbridge_api.main:app --app-dir . --reload --port 8000
```

The web app can remain running; refresh the page after the API restarts.



## Live demo: classify a complete isolated sign

The live demo uses a **record-then-classify** workflow. Start the camera, click **شروع ضبط یک علامت**, perform one complete sign, then click **پایان حرکت و تشخیص**. The browser sends the entire captured sequence to `POST /api/v1/predict/clip`; the API resamples the complete clip to the same 32-frame input length used by training and returns the top-five candidates.

This is deliberately different from classifying an arbitrary rolling 32-frame webcam window. ISLR101 contains isolated sign clips, so the complete-clip workflow better matches the training distribution. The returned softmax score is a model score, not a calibrated probability or proof that the sign was translated correctly. Validate any demonstration labels with an Iranian Sign Language user.

## Temporal recognition and live inference

ISLR101 contains complete isolated-sign video sequences, not static hand poses. The training pipeline resamples each clip to a fixed temporal sequence and trains a bidirectional GRU over all frames. Manual webcam recording is **not required** to train the 101-class ISLR101 model.

The live camera currently sends a rolling 32-frame window. This is a practical baseline, but a rolling window is not guaranteed to start at the beginning and end at the completion of a sign. Therefore, a model can perform well on isolated dataset clips and still behave poorly in a continuous webcam stream. Reliable continuous recognition needs sign-boundary segmentation (or an explicit start/stop capture for each test sign), followed by classification of the complete sequence.

The webcam preview is mirrored with CSS, but the raw camera frame sent to MediaPipe is not mirrored. MediaPipe handedness labels assume mirrored input, so the browser adapter swaps its left/right labels before matching the OpenPose feature order.

The API exposes the model's training metadata at `/api/v1/model/status` and returns the top-five class probabilities for each live prediction. Use these diagnostics to distinguish a genuinely ambiguous sign from a model that has collapsed onto one class.

For the 101-class demo, train from ISLR101:

```bash
bash scripts/train_islr101.sh
```

Then restart FastAPI. The local-sample collection panel is optional and is only for later camera-specific adaptation; it is not part of the required training workflow.

## Train from samples recorded in the web app

After collecting consented samples, you can train a smaller local vocabulary:

```bash
python -m ml.signbridge_ml.train --source local --epochs 40
```

This replaces the 101-class checkpoint with a model for the locally recorded labels. Do not do this until you have at least two labels and several varied examples per label. For a meaningful evaluation, record multiple signers and reserve at least one signer for validation.

## Data, licensing, and limitations

ISLR101 is an isolated-word dataset, not a continuous sentence corpus. It can support a limited-vocabulary word-recognition demonstration, but it does not establish continuous Persian Sign Language translation.

The upstream ISLR101 GitHub repository does not include an explicit software/data license file. The dataset must not be redistributed from this repository. Before public distribution, commercial use, or publishing trained weights derived from it, obtain and follow the dataset authors' permission and terms. Cite: Hossein Ranjbar and Alireza Taheri, “ISLR101: an Iranian Word-Level Sign Language Recognition Dataset” (2025), and the upstream repository.

The upstream train/test partitions contain all listed signers across both partitions, so the provided test accuracy is clip-level, not a signer-independent generalization estimate. Report it as a benchmark result, not as real-world translation accuracy.

## Privacy and safety

Do not commit `data/islr101/`, `data/samples.jsonl`, raw videos, or identifying recordings. The app stores landmark coordinates, which may still be sensitive biometric data. Obtain informed consent, use anonymous signer IDs, and protect/delete data appropriately.

Do not rely on this prototype for medical, legal, emergency, or other high-stakes communication. Always let the signer review and correct captions. Continuous free-form translation remains future work.
