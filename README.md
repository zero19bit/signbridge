# SignBridge

**Persian Sign Language Recognition — 72-hour festival MVP**

SignBridge is an experimental web prototype for recognizing a small, explicitly configured vocabulary of Iranian Sign Language signs from a live webcam stream and displaying recognized labels as captions. It is a research prototype, not a validated general-purpose interpreter.

## Current scope

- Browser webcam capture with explicit camera permission.
- MediaPipe hand and pose landmark extraction in the browser.
- WebSocket streaming of timestamped landmarks to FastAPI.
- A temporal GRU classifier interface for a locally trained model.
- Live caption UI with confidence and optional Persian text-to-speech.
- Sample collection with explicit consent.

## Important limitation

ISLR101 is a word-level / isolated-sign dataset with 101 labels. It does not by itself provide continuous conversational translation. This MVP can demonstrate a limited vocabulary and temporal sequence handling; it must not be described as unrestricted Persian Sign Language translation. Continuous translation requires consented continuous-sentence recordings, expert annotation, signer-independent evaluation, and further translation modeling.

## Repository layout

- `apps/web`: React + Vite client
- `apps/api`: FastAPI + WebSocket service
- `ml`: training and model utilities
- `docs`: architecture, data notes, and demo checklist

## Run locally

Run commands from the repository root.

### Install JavaScript dependencies

```bash
npm install --include=dev
npm run setup:vision-assets
```

The setup script copies MediaPipe WASM assets from the hoisted npm workspace location and downloads the hand and pose landmark models into `apps/web/public`.

### Start the API

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r apps/api/requirements.txt
uvicorn signbridge_api.main:app --app-dir apps/api --reload --host 0.0.0.0 --port 8000
```

### Start the web app

In another terminal, from the repository root:

```bash
npm run dev:web
```

Open `http://localhost:5173`. Camera access requires localhost or HTTPS and explicit browser permission.

## Train a local model

Collect consented samples in the web interface, then run:

```bash
pip install -r ml/requirements.txt
python -m ml.signbridge_ml.train --data data/samples.jsonl --output ml/models/signbridge.pt
```

The initial training script is a baseline only. For credible evaluation, split by signer rather than randomly by clip, and ensure each class has sufficient samples from multiple signers.

## Data, licensing, and privacy

Do not commit raw videos or personally identifying recordings. Store datasets outside Git and use anonymized signer IDs. Obtain informed consent and confirm dataset/model licenses before use. The browser streams landmarks rather than raw video by default, but landmarks can still be sensitive biometric information and must be protected.

## Model status

The repository does not include a trained Iranian Sign Language checkpoint. Until the model has been trained on permitted data and evaluated with fluent signers not represented in training, outputs must not be relied on for real-world communication.

## Safety

Do not use this prototype for medical, legal, emergency, or other high-stakes communication. Always let the signer review and correct captions.

## License

Code license and dataset licenses must be checked and declared before public distribution. Third-party datasets, models, and assets retain their original licenses.
