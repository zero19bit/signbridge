from __future__ import annotations
from pathlib import Path
import os

from .features import FEATURE_DIM


class SignModel:
    def __init__(self):
        self.model = None
        self.labels: list[str] = []
        self.loaded = False
        self.error: str | None = None
        self.metadata: dict = {}
        default_path = Path(__file__).resolve().parents[3] / "ml" / "models" / "signbridge.pt"
        self.path = Path(os.getenv("SIGNBRIDGE_MODEL_PATH", str(default_path))).resolve()
        self._load()

    def _load(self):
        if not self.path.exists():
            self.error = f"مدل آموزش‌دیده پیدا نشد: {self.path}"
            return
        try:
            import torch
            from ml.signbridge_ml.network import SignGRU

            checkpoint = torch.load(self.path, map_location="cpu", weights_only=False)
            input_dim = int(checkpoint["input_dim"])
            if input_dim != FEATURE_DIM:
                raise ValueError(
                    f"ابعاد مدل ({input_dim}) با ویژگی‌های زنده ({FEATURE_DIM}) یکسان نیست؛ "
                    "مدل را با نسخه فعلی features.py دوباره آموزش دهید."
                )
            labels = checkpoint["labels"]
            self.metadata = {
                key: checkpoint.get(key)
                for key in ("dataset", "class_count", "train_samples", "validation_samples", "validation_accuracy", "test_accuracy")
            }
            model = SignGRU(
                input_dim=input_dim,
                hidden=int(checkpoint.get("hidden", 128)),
                num_classes=len(labels),
            )
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            self.model, self.labels, self.loaded = model, labels, True
        except Exception as exc:
            self.error = f"بارگذاری مدل ناموفق بود: {exc}"

    def predict_details(self, sequence, top_k: int = 5):
        if not self.loaded:
            return None
        try:
            import torch
            x = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits = self.model(x)
                probs = torch.softmax(logits, dim=-1)[0]
                count = min(max(1, int(top_k)), len(self.labels))
                values, indices = torch.topk(probs, k=count)
            top = [
                {"label": self.labels[int(index)], "confidence": float(value)}
                for value, index in zip(values, indices)
            ]
            return {
                "label": top[0]["label"],
                "confidence": top[0]["confidence"],
                "topk": top,
            }
        except Exception as exc:
            self.error = f"خطای inference: {exc}"
            return None

    def predict(self, sequence):
        details = self.predict_details(sequence, top_k=1)
        if details is None:
            return None
        return details["label"], details["confidence"]
