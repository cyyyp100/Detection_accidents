# ============================================================
# INFERENCE — CPU-OPTIMIZED ResNet18 + Transformer
# ============================================================

import os
import cv2
import csv
import torch
import numpy as np
from tqdm import tqdm
from torch import nn
from torchvision import models, transforms

# =========================
# CONFIG
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TEST_DIR = os.path.join(BASE_DIR, "data", "test-data")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "model_gpu_transformer.pth")
OUTPUT_CSV = os.path.join(BASE_DIR, "submission_gpu_transformer.csv")

IMG_SIZE = 224
NUM_FRAMES = 16   # ⚠️ DOIT matcher l'entraînement

# Device (CUDA > MPS > CPU)
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"[INFO] Using device: {DEVICE}")

torch.set_num_threads(os.cpu_count())
torch.backends.mkldnn.enabled = True

# =========================
# TRANSFORM (IDENTIQUE TRAIN)
# =========================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# =========================
# VIDEO UTILS
# =========================
def get_frames_uniform(video_path, num_frames=16):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(0, length - 1), num_frames).astype(int)

    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

    cap.release()

    # fallback sécurité
    if len(frames) == 0:
        raise RuntimeError(f"No frames read from {video_path}")

    return frames

# =========================
# MODEL (IDENTIQUE TRAIN)
# =========================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class VideoModel(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        D = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.encoder = backbone

        self.pos = PositionalEncoding(D)
        layer = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=4,
            dim_feedforward=1024,
            batch_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(D, 1)

    def forward(self, x, lengths=None):
        B, T, C, H, W = x.shape
        x = self.encoder(x.view(B * T, C, H, W)).view(B, T, -1)
        x = self.pos(x)
        x = self.tr(x)
        x = x.mean(dim=1)
        return self.head(x)

def load_model():
    model = VideoModel().to(DEVICE)
    state = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model

# =========================
# INFERENCE
# =========================
def main():
    if not os.path.exists(TEST_DIR):
        raise RuntimeError(f"Test dir not found: {TEST_DIR}")

    video_files = sorted(
        f for f in os.listdir(TEST_DIR) if f.lower().endswith(".mp4")
    )

    if len(video_files) == 0:
        print("[WARN] No test videos found.")
        return

    model = load_model()
    results = []

    with torch.no_grad():
        for vid in tqdm(video_files, desc="Inference"):
            path = os.path.join(TEST_DIR, vid)

            frames = get_frames_uniform(path, NUM_FRAMES)
            frames = [transform(fr) for fr in frames]

            seq = torch.stack(frames).unsqueeze(0).to(DEVICE)
            logits = model(seq)
            prob = torch.sigmoid(logits).item()
            pred = 1 if prob >= 0.5 else 0

            vid_id = os.path.splitext(vid)[0]
            results.append((vid_id, pred, prob))

    # =========================
    # WRITE CSV
    # =========================
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video_id", "label"])
        for vid_id, label, prob in results:
            writer.writerow([vid_id, label])

    print(f"\n✔ Saved predictions to: {OUTPUT_CSV}")

# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    torch.multiprocessing.freeze_support()
    main()
