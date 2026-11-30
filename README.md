# SignBridge

**Persian Sign Language Recognition — 72-hour festival MVP**

SignBridge is an experimental web prototype for recognizing a small, explicitly configured vocabulary of Iranian Sign Language (ZSL/ISL) signs from a live webcam stream and displaying the recognized labels as captions. It is a research prototype, not a validated general-purpose interpreter.

## Current scope

- Browser webcam capture with explicit camera permission.
- MediaPipe Holistic-style landmark extraction in the browser.
- WebSocket streaming of timestamped pose/hand landmarks to FastAPI.
- A temporal GRU classifier interface for a locally trained model.
- Live caption UI with confidence and an optional Persian text-to-speech action.
- Synthetic/demo mode is clearly marked and must not be represented as real sign recognition.

## Important limitation

The public ISLR101 dataset is **word-level / isolated-sign**, with 101 labels. It does not by itself provide continuous conversational translation. This MVP can demonstrate a limited vocabulary and temporal sequence handling; it must not be described as unrestricted Persian Sign Language translation. Continuous translation requires consented continuous-sentence recordings, expert annotation, signer-independent evaluation, and language-model/translation work.

## Repository layout

- `apps/web`: React + Vite client
- `apps/api`: FastAPI + WebSocket service
- `ml`: training and model utilities
- `docs`: architecture, data notes, and demo checklist

## Run locally

### API

```bash
cd apps/api
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn signbridge_api.main:app --reload --host 0.0.0.0 --port 8000
```

### Web

In another terminal:

```bash
cd apps/web
npm install
npm run dev
```

Set `VITE_WS_URL=ws://localhost:8000/api/v1/stream` in `apps/web/.env` if needed.

## Data and model

Do not commit raw videos or personally identifying recordings. Store datasets outside Git and use manifests with anonymized signer IDs. Obtain informed consent and confirm dataset licenses before using any recording or pretrained checkpoint.

The model is not ready for real-world reliance until it has been trained on permitted Iranian Sign Language data and independently evaluated with fluent signers, including people not represented in training.

## Safety and privacy

- Camera access starts only after the user clicks the start button.
- The prototype streams landmark coordinates, not raw video, by default.
- Provide a clear stop control.
- Do not use output for medical, legal, emergency, or other high-stakes communication.
- Always allow the signer to correct the caption.

## License

Code license and dataset licenses must be checked and declared before public distribution. Third-party datasets, models, and assets retain their original licenses.
