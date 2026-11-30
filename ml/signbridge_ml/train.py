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

from signbridge_api.features import FEATURE_DIM, SEQ_LEN, resample_frames, resample_sequence
from signbridge_ml.network import SignGRU


def load_label_map(path: Path) -> dict[int, str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {int(key): str(value["fa"]) for key, value in raw.items()}


def load_islr_split(data_dir: Path, split: str, label_map: dict[int, str]):
    data_path = data_dir / f"islr101_{split}.npy"
    labels_path = data_dir / f"islr101_{split}_label.npy"
    if not data_path.exists() or not labels_path.exists():
        raise SystemExit(
            f"فایل‌های دیتاست پیدا نشدند. ابتدا اجرا کنید: bash scripts/download_islr101.sh\n"
            f"فایل مورد انتظار: {data_path} و {labels_path}"
        )

    data = np.load(data_path, mmap_mode="r")
    numeric_labels = np.asarray(np.load(labels_path), dtype=np.int64).reshape(-1)
    if data.ndim != 5:
        raise SystemExit(f"ساختار دیتاست غیرمنتظره است: {data.shape}; انتظار (N,C,T,V,M)")
    if data.shape[1] != 3 or data.shape[3] != 67 or data.shape[4] != 1:
        raise SystemExit(
            f"ابعاد اسکلت مورد انتظار (N,3,T,67,1) است، اما دریافت شد: {data.shape}"
        )
    if len(data) != len(numeric_labels):
        raise SystemExit(f"تعداد نمونه‌ها و برچسب‌ها برابر نیست: {len(data)} != {len(numeric_labels)}")

    sequences = np.empty((len(data), SEQ_LEN, FEATURE_DIM), dtype=np.float32)
    for index in range(len(data)):
        # ISLR101 layout is (C,T,V,M); graph order is BODY_25 + left hand + right hand.
        sequence = np.asarray(data[index, :, :, :, 0], dtype=np.float32).transpose(1, 2, 0)
        sequence = sequence.reshape(sequence.shape[0], FEATURE_DIM)
        sequence = np.nan_to_num(sequence, nan=0.0, posinf=0.0, neginf=0.0)

        # OpenPose releases may store image-pixel coordinates; MediaPipe live
        # landmarks are normalized to [0,1]. Normalize pixel coordinates safely.
        max_xy = float(np.max(np.abs(sequence[:, :2 * 67]))) if sequence.size else 0.0
        if max_xy > 2.0:
            sequence[:, 0::3] /= 800.0
            sequence[:, 1::3] /= 600.0
        sequence[:, 2::3] = np.clip(sequence[:, 2::3], 0.0, 1.0)
        sequences[index] = resample_sequence(sequence)

    missing = sorted(set(numeric_labels.tolist()) - set(label_map))
    if missing:
        raise SystemExit(f"برچسب‌های فارسی برای کلاس‌های زیر وجود ندارد: {missing}")
    labels = np.asarray([label_map[int(value)] for value in numeric_labels], dtype=object)
    return sequences, labels


def load_local_samples(path: Path):
    if not path.exists():
        raise SystemExit(f"فایل نمونه‌های محلی وجود ندارد: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("consent") and row.get("frames"):
                rows.append(row)
    if not rows:
        raise SystemExit("هیچ نمونه رضایت‌محوری برای آموزش محلی وجود ندارد.")
    labels = sorted({str(row["label"]).strip() for row in rows})
    counts = {label: sum(str(row["label"]).strip() == label for row in rows) for label in labels}
    if len(labels) < 2 or min(counts.values()) < 3:
        raise SystemExit(f"برای آموزش محلی حداقل دو کلاس و سه نمونه از هر کلاس لازم است: {counts}")
    x = np.stack([resample_frames(row["frames"]) for row in rows]).astype(np.float32)
    y = np.asarray([str(row["label"]).strip() for row in rows], dtype=object)
    return x, y


def stratified_split(y: np.ndarray, validation_fraction: float, seed: int):
    rng = np.random.default_rng(seed)
    train_indices, val_indices = [], []
    for label in sorted(set(y.tolist())):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)
        val_count = max(1, int(round(len(indices) * validation_fraction)))
        if val_count >= len(indices):
            val_count = len(indices) - 1
        if val_count < 1:
            raise SystemExit(f"برای کلاس «{label}» نمونه کافی برای train/validation وجود ندارد.")
        val_indices.extend(indices[:val_count].tolist())
        train_indices.extend(indices[val_count:].tolist())
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return np.asarray(train_indices), np.asarray(val_indices)


def evaluate(model, x, y, device):
    model.eval()
    with torch.no_grad():
        logits = model(x.to(device))
        predictions = logits.argmax(dim=-1).cpu()
        accuracy = (predictions == y).float().mean().item()
    return accuracy


def main():
    parser = argparse.ArgumentParser(description="Train SignBridge on Iranian Sign Language data")
    parser.add_argument("--source", choices=("islr101", "local"), default="islr101")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data" / "islr101")
    parser.add_argument("--local-data", type=Path, default=ROOT / "data" / "samples.jsonl")
    parser.add_argument("--labels-map", type=Path, default=ROOT / "ml" / "labels" / "islr101_fa.json")
    parser.add_argument("--output", type=Path, default=ROOT / "ml" / "models" / "signbridge.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--validation-fraction", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=7)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    if args.source == "islr101":
        label_map = load_label_map(args.labels_map)
        x, y = load_islr_split(args.dataset_dir, "train", label_map)
        x_test, y_test = load_islr_split(args.dataset_dir, "test", label_map)
        source_name = "ISLR101"
    else:
        x, y = load_local_samples(args.local_data)
        x_test, y_test = None, None
        source_name = "local-consented-samples"

    classes = sorted(set(y.tolist()))
    class_to_id = {label: index for index, label in enumerate(classes)}
    y_ids = np.asarray([class_to_id[label] for label in y], dtype=np.int64)
    train_idx, val_idx = stratified_split(y, args.validation_fraction, args.seed)

    train_ds = TensorDataset(torch.from_numpy(x[train_idx]), torch.from_numpy(y_ids[train_idx]))
    val_x = torch.from_numpy(x[val_idx])
    val_y = torch.from_numpy(y_ids[val_idx])
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignGRU(FEATURE_DIM, args.hidden, len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    best_state = None
    epochs_without_improvement = 0

    print(f"Dataset: {source_name}")
    print(f"Samples: {len(x)} train-source, {0 if x_test is None else len(x_test)} official test")
    print(f"Classes: {len(classes)} | Feature width: {FEATURE_DIM} | Sequence length: {SEQ_LEN}")
    print(f"Device: {device}")

    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        val_accuracy = evaluate(model, val_x, val_y, device)
        mean_loss = float(np.mean(losses)) if losses else 0.0
        print(
            f"epoch {epoch + 1:02d}/{args.epochs} "
            f"loss={mean_loss:.4f} validation_accuracy={val_accuracy:.4f}"
        )

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping: validation score did not improve.")
                break

    if best_state is None:
        raise SystemExit("آموزش مدل checkpoint تولید نکرد.")
    model.load_state_dict(best_state)
    test_accuracy = None
    if x_test is not None:
        test_ids = np.asarray([class_to_id[label] for label in y_test], dtype=np.int64)
        test_accuracy = evaluate(model, torch.from_numpy(x_test), torch.from_numpy(test_ids), device)
        print(f"Official test accuracy (clip split; not signer-independent): {test_accuracy:.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "labels": classes,
        "input_dim": FEATURE_DIM,
        "seq_len": SEQ_LEN,
        "hidden": args.hidden,
        "validation_accuracy": best_accuracy,
        "test_accuracy": test_accuracy,
        "dataset": source_name,
        "class_count": len(classes),
        "train_samples": int(len(train_idx)),
        "validation_samples": int(len(val_idx)),
    }, args.output)
    print(f"Saved model: {args.output}")
    print(f"Best validation accuracy: {best_accuracy:.4f}")


if __name__ == "__main__":
    main()
