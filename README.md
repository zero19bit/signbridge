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


## Emergency camera calibration for the live demo

The 101-class ISLR101 checkpoint is trained from OpenPose landmarks, while the browser demo extracts MediaPipe landmarks. The feature adapter maps both to 67 points, but this is still a cross-extractor domain shift. A strong score on the dataset's own clip split does not guarantee reliable predictions from a different webcam, signer, or landmark extractor.

If the live demo repeatedly predicts one word, do **not** present that as successful translation. Build a small camera-matched vocabulary instead:

1. Ask a signer who knows Iranian Sign Language to demonstrate each target sign consistently.
2. In the web app's **ساخت دیتاست آموزشی** panel, enter one label and an anonymous signer ID.
3. Give informed consent, record the sign for about 2–4 seconds, then stop and save it.
4. Record **10–15 varied clips per label** (different starts/stops and natural repetitions). Start with only 5–10 signs that can be demonstrated and verified at the festival.
5. From the repository root, with the API virtual environment active, run:

   ```bash
   bash scripts/train_local.sh
   ```

6. Restart FastAPI. The local checkpoint replaces the 101-class model for this demo. The script keeps a backup of the original checkpoint at `ml/models/signbridge_islr101_backup.pt`.

At least 3 samples per label are required to run the trainer, but this is only a technical minimum, not a reliable dataset. If there are fewer than 10 per label, expect overfitting. Never label an unverified gesture as correct; ask an Iranian Sign Language user to validate the vocabulary and output.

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
