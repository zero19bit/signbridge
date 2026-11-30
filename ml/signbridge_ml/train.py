from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps" / "api"))
sys.path.insert(0, str(ROOT / "ml"))
from signbridge_api.features import resample_frames, FEATURE_DIM, SEQ_LEN
from signbridge_ml.network import SignGRU

def read_samples(path: Path):
    sequences, labels = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("consent"):
            continue
        sequences.append(resample_frames(row["frames"]))
        labels.append(str(row["label"]).strip())
    return sequences, labels

def main():
    parser = argparse.ArgumentParser(description="Train a small SignBridge temporal sign classifier")
    parser.add_argument("--data", default=str(ROOT / "data" / "samples.jsonl"))
    parser.add_argument("--output", default=str(ROOT / "ml" / "models" / "signbridge.pt"))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    sequences, labels_raw = read_samples(Path(args.data))
    classes = sorted(set(labels_raw))
    counts = {label: labels_raw.count(label) for label in classes}
    if len(classes) < 2:
        raise SystemExit("حداقل دو کلاس متفاوت لازم است.")
    if min(counts.values()) < 3:
        raise SystemExit(f"برای هر کلاس حداقل ۳ نمونه لازم است. شمارش فعلی: {counts}")
    label_to_id = {label: i for i, label in enumerate(classes)}
    x = np.stack(sequences).astype(np.float32)
    y = np.array([label_to_id[label] for label in labels_raw], dtype=np.int64)
    train_parts, val_parts = [], []
    for class_id in range(len(classes)):
        class_indices = np.where(y == class_id)[0]
        np.random.shuffle(class_indices)
        val_count = max(1, int(round(len(class_indices) * 0.2)))
        val_parts.extend(class_indices[:val_count].tolist())
        train_parts.extend(class_indices[val_count:].tolist())
    train_idx, val_idx = np.array(train_parts), np.array(val_parts)
    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)
    train_ds = TensorDataset(torch.tensor(x[train_idx]), torch.tensor(y[train_idx]))
    val_x, val_y = torch.tensor(x[val_idx]), torch.tensor(y[val_idx])
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignGRU(FEATURE_DIM, 128, len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best = 0.0
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        model.eval()
        with torch.no_grad():
            logits = model(val_x.to(device))
            accuracy = (logits.argmax(-1).cpu() == val_y).float().mean().item()
        print(f"epoch {epoch + 1:02d}/{args.epochs} loss={total_loss / max(1, len(loader)):.4f} val_acc={accuracy:.3f}")
        if accuracy >= best:
            best = accuracy
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "state_dict": model.cpu().state_dict(),
                "labels": classes,
                "input_dim": FEATURE_DIM,
                "seq_len": SEQ_LEN,
                "hidden": 128,
                "validation_accuracy": best,
                "sample_counts": counts,
            }, output)
            model.to(device)
    print(f"Saved {args.output}; best validation accuracy={best:.3f}; counts={counts}")

if __name__ == "__main__":
    main()
