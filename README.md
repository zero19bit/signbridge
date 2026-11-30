# SignBridge

**Persian Sign Language Recognition — festival MVP**

SignBridge is an experimental webcam prototype for collecting consented motion-landmark samples and training a limited-vocabulary Iranian Sign Language classifier. It is not a validated general-purpose interpreter.

## Current scope

- Browser webcam capture with explicit camera permission.
- MediaPipe hand and pose landmark extraction in the browser.
- WebSocket streaming of timestamped landmarks to FastAPI.
- Consent-based, labeled sample collection.
- Temporal GRU classifier and live caption interface.
- Optional Persian browser text-to-speech.

## Important limitation

ISLR101 is a word-level / isolated-sign dataset. It does not by itself provide continuous conversational translation. This MVP recognizes only the labels represented in its own permitted training samples. It must not be described as unrestricted Persian Sign Language translation. Sign labels and recordings should be reviewed by fluent Iranian Sign Language users.

## Install and run

Run commands from the repository root.

### JavaScript dependencies and MediaPipe assets

```bash
npm install --include=dev
npm run setup:vision-assets
npm run dev:web
```

Open `http://localhost:5173`. Camera access requires localhost or HTTPS and explicit browser permission.

### API

In another terminal:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r apps/api/requirements.txt
uvicorn signbridge_api.main:app --app-dir apps/api --reload --host 0.0.0.0 --port 8000
```

Health: `http://localhost:8000/health`

Dataset counts: `http://localhost:8000/api/v1/samples/stats`

## Collect training samples

1. Start both the API and web app.
2. Enable the camera and wait for the WebSocket connection.
3. Enter a short label and an anonymous signer ID (for example `signer_01`).
4. Obtain the signer's informed consent.
5. Record one complete sign for about 2–4 seconds, then stop.
6. Repeat each label at least 15 times; include multiple signers and natural variations.
7. Only use labels verified by a fluent Iranian Sign Language user.

The API rejects clips that are too short or contain no hand landmarks in most frames. It stores landmark coordinates in `data/samples.jsonl`, not raw video. Landmark data is still potentially sensitive biometric data: protect it and delete it when no longer needed.

## Train the model

From the repository root:

```bash
pip install -r ml/requirements.txt
python -m ml.signbridge_ml.train --epochs 45
```

The script uses a signer-held-out validation split when the data supports it; otherwise it warns that validation is clip-level. A small dataset can overfit and is not evidence of general translation accuracy.

After training, restart the API so it loads the new checkpoint:

```bash
# stop uvicorn with Ctrl+C, then run it again
uvicorn signbridge_api.main:app --app-dir apps/api --reload --host 0.0.0.0 --port 8000
```

## Data, licensing, and privacy

Do not commit `data/samples.jsonl`, raw videos, or personally identifying recordings. Store datasets outside Git and use anonymous signer IDs. Obtain informed consent and confirm dataset/model licenses before use.

## Safety

Do not use this prototype for medical, legal, emergency, or other high-stakes communication. Always let the signer review and correct captions. Continuous free-form translation remains future work.
