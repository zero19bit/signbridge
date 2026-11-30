.PHONY: api web train
api:
	cd apps/api && uvicorn signbridge_api.main:app --reload --host 0.0.0.0 --port 8000
web:
	npm run dev:web
train:
	python -m ml.signbridge_ml.train --data data/samples.jsonl --output ml/models/signbridge.pt
