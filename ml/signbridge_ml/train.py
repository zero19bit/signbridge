from __future__ import annotations
import argparse
import json
import random
import sys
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
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("consent") and row.get("frames"):
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Train SignBridge on consented sign samples")
    parser.add_argument("--data", default=str(ROOT / "data" / "samples.jsonl"))
    parser.add_argument("--output", default=str(ROOT / "ml" / "models" / "signbridge.pt"))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-signer", default="")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    rows = read_samples(Path(args.data))
    if not rows:
        raise SystemExit("هیچ نمونه رضایت‌محور پیدا نشد.")

    labels = sorted({str(row["label"]).strip() for row in rows})
    counts = {label: sum(str(row["label"]).strip() == label for row in rows) for label in labels}
    if len(labels) < 2:
        raise SystemExit("حداقل دو علامت متفاوت لازم است.")
    if min(counts.values()) < 3:
        raise SystemExit(f"برای هر علامت حداقل ۳ نمونه لازم است. شمارش فعلی: {counts}")

    x = np.stack([resample_frames(row["frames"]) for row in rows]).astype(np.float32)
    label_to_id = {label: index for index, label in enumerate(labels)}
    y = np.array([label_to_id[str(row["label"]).strip()] for row in rows], dtype=np.int64)
    signers = np.array([str(row.get("signer_id", "unknown")) for row in rows])

    signer_split_used = False
    unique_signers = sorted(set(signers.tolist()))
    validation_signer = args.validation_signer.strip()
    if not validation_signer and len(unique_signers) >= 2:
        validation_signer = unique_signers[-1]

    if validation_signer and validation_signer in unique_signers:
        val_idx = np.where(signers == validation_signer)[0]
        train_idx = np.where(signers != validation_signer)[0]
        train_classes = set(y[train_idx].tolist())
        val_classes = set(y[val_idx].tolist())
        if len(train_idx) and train_classes == set(range(len(labels))) and val_classes:
            signer_split_used = True
        else:
            print("WARNING: signer-independent split lacks class coverage; falling back to stratified clip split.")
            train_idx = np.array([], dtype=int)
            val_idx = np.array([], dtype=int)

    if not signer_split_used:
        train_parts, val_parts = [], []
        for class_id in range(len(labels)):
            class_indices = np.where(y == class_id)[0]
            np.random.shuffle(class_indices)
            val_count = max(1, int(round(len(class_indices) * 0.2)))
            val_parts.extend(class_indices[:val_count].tolist())
            train_parts.extend(class_indices[val_count:].tolist())
        train_idx = np.array(train_parts, dtype=int)
        val_idx = np.array(val_parts, dtype=int)
        print("WARNING: validation is clip-level, not signer-independent. Collect data from more signers for a stronger evaluation.")
    else:
        print(f"Validation signer held out: {validation_signer}")

    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)
    train_ds = TensorDataset(torch.tensor(x[train_idx]), torch.tensor(y[train_idx]))
    val_x = torch.tensor(x[val_idx])
    val_y = torch.tensor(y[val_idx])
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignGRU(FEATURE_DIM, 128, len(labels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best = -1.0

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        with torch.no_grad():
            logits = model(val_x.to(device))
            accuracy = (logits.argmax(-1).cpu() == val_y).float().mean().item()

        print(f"epoch {epoch + 1:02d}/{args.epochs} loss={total_loss / max(1, len(loader)):.4f} val_acc={accuracy:.3f}")
        if accuracy > best:
            best = accuracy
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "state_dict": model.cpu().state_dict(),
                "labels": labels,
                "input_dim": FEATURE_DIM,
                "seq_len": SEQ_LEN,
                "hidden": 128,
                "validation_accuracy": best,
                "sample_counts": counts,
                "validation_signer": validation_signer if signer_split_used else None,
            }, output)
            model.to(device)

    print(f"Saved {args.output}; best validation accuracy={best:.3f}; counts={counts}")


if __name__ == "__main__":
    main()
