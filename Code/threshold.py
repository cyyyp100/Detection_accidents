import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

# ====== IMPORTS DE TON PROJET ======
from CNN_RNN import (
    CNNEncoder,
    VideoLSTMClassifier,
    LabeledVideoSequenceDataset,
    UnlabeledVideoSequenceDataset,
    pad_collate_fn,
    VAL_TRANSFORM,
    FRAME_STRIDE,
)

# ============================================================
# CONFIG
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, "data", "train-data")
TEST_DIR = os.path.join(BASE_DIR, "data", "test-data")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "best_model.pth")
OUT_CSV = os.path.join(BASE_DIR, "test_predictions_seuil.csv")

BATCH_SIZE = 8
MAX_FRAMES = 100

# Device
if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

print(f"🖥️  Device: {DEVICE}")

# ============================================================
# CHARGEMENT MODÈLE
# ============================================================
def load_model(checkpoint_path: str, device: str) -> torch.nn.Module:
    encoder = CNNEncoder(pretrained=False)

    model = VideoLSTMClassifier(
        encoder=encoder,
        hidden_size=512,
        num_layers=2,
        dropout=0.3,
        use_attention=True,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False  # IMPORTANT PyTorch 2.6+
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"✅ Modèle chargé (epoch {checkpoint['epoch'] + 1})")
    return model


# ============================================================
# CALIBRATION DU SEUIL (VALIDATION)
# ============================================================
@torch.no_grad()
def collect_val_probs(model, loader, device):
    model.eval()
    probs, labels = [], []

    for frames, lengths, y in loader:
        frames = frames.to(device)
        lengths = lengths.to(device)

        logits = model(frames, lengths)
        p = torch.sigmoid(logits).detach().cpu().numpy()

        probs.extend(p)
        labels.extend(y.numpy())

    return np.array(probs), np.array(labels)


def find_best_threshold(probs, labels):
    best_thr, best_f1 = 0.5, 0.0

    for thr in np.linspace(0, 0.9, 81):
        preds = (probs >= thr).astype(int)

        tp = ((preds == 1) & (labels == 1)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        fn = ((preds == 0) & (labels == 1)).sum()

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    return best_thr, best_f1


# ============================================================
# MAIN
# ============================================================
def main():
    model = load_model(CHECKPOINT_PATH, DEVICE)

    # ---------- VALIDATION (pour calibration) ----------
    full_dataset = LabeledVideoSequenceDataset(
        TRAIN_DIR,
        transform=VAL_TRANSFORM,
        stride=FRAME_STRIDE,
        max_frames=MAX_FRAMES,
    )

    # même split que ton training (15% val, seed=42)
    n_total = len(full_dataset)
    indices = np.arange(n_total)
    np.random.seed(42)
    np.random.shuffle(indices)

    n_val = int(0.15 * n_total)
    val_indices = indices[:n_val]

    val_dataset = Subset(full_dataset, val_indices)

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=pad_collate_fn,
        num_workers=0,
    )

    val_probs, val_labels = collect_val_probs(model, val_loader, DEVICE)
    best_thr, best_f1 = find_best_threshold(val_probs, val_labels)

    print(f"\n🎯 Seuil optimal (calibré sur validation) = {best_thr:.3f}")
    print(f"📈 F1 validation avec ce seuil = {best_f1:.4f}")

    # ---------- TEST ----------
    test_dataset = UnlabeledVideoSequenceDataset(
        TEST_DIR,
        transform=VAL_TRANSFORM,
        stride=FRAME_STRIDE,
        max_frames=MAX_FRAMES,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=pad_collate_fn,
        num_workers=0,
    )

    with open(OUT_CSV, "w", encoding="utf-8") as f:
        f.write("video_id,label\n")

        for frames, lengths, paths in test_loader:
            frames = frames.to(DEVICE)
            lengths = lengths.to(DEVICE)

            logits = model(frames, lengths)
            probs = torch.sigmoid(logits).detach().cpu().numpy()

            for path, prob in zip(paths, probs):
                vid_id = os.path.splitext(os.path.basename(path))[0]
                label = 1 if prob >= best_thr else 0
                f.write(f"{vid_id},{label}\n")

    print(f"\n✅ CSV généré avec seuil calibré → {OUT_CSV}")


if __name__ == "__main__":
    main()
