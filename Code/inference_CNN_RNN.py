import os
import torch
from torch.utils.data import DataLoader

# ====== IMPORTS DE TON PROJET ======
from CNN_RNN import (
    CNNEncoder,
    VideoLSTMClassifier,
    UnlabeledVideoSequenceDataset,
    pad_collate_fn,
    VAL_TRANSFORM,
    FRAME_STRIDE,
)

# ============================================================
# CONFIG
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.path.join(BASE_DIR, "data", "test-data")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "best_model.pth")
OUT_CSV = os.path.join(BASE_DIR, "test_predictions.csv")

BATCH_SIZE = 8
MAX_FRAMES = 100
THRESHOLD = 0.5  # 1 = accident, 0 = non-accident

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
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"✅ Modèle chargé (epoch {checkpoint['epoch'] + 1})")
    return model


# ============================================================
# INFÉRENCE + EXPORT CSV (FORMAT OFFICIEL)
# ============================================================


@torch.no_grad()
def run_inference():
    model = load_model(CHECKPOINT_PATH, DEVICE)

    dataset = UnlabeledVideoSequenceDataset(
        root_dir=TEST_DIR,
        transform=VAL_TRANSFORM,
        stride=FRAME_STRIDE,
        max_frames=MAX_FRAMES,
    )

    if len(dataset) == 0:
        print("ℹ️  Aucune vidéo à inférer")
        return

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=pad_collate_fn,
        num_workers=0,
    )

    with open(OUT_CSV, "w", encoding="utf-8") as f:
        f.write("video_id,label\n")

        for frames, lengths, paths in loader:
            frames = frames.to(DEVICE)
            lengths = lengths.to(DEVICE)

            logits = model(frames, lengths)
            probs = torch.sigmoid(logits).cpu().numpy()

            for path, prob in zip(paths, probs):
                vid_id = os.path.splitext(os.path.basename(path))[0]
                label = 1 if prob >= THRESHOLD else 0
                f.write(f"{vid_id},{label}\n")

    print(f"✅ CSV généré : {OUT_CSV}")


# ============================================================
if __name__ == "__main__":
    run_inference()
