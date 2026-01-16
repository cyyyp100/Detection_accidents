import os
import platform
import cv2
import csv
import math
from typing import List, Optional

import torch
from torch import nn
from torchvision import models, transforms
from tqdm import tqdm

# =========================
# CONFIG
# =========================
# Resolve paths relative to this file so you can run the script from anywhere.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Unlabeled test videos live directly inside this folder (no pos/neg subfolders)
TEST_DIR = os.path.join(BASE_DIR, "data", "test-data")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "accident_cnn_transformer.pth")
OUTPUT_CSV = os.path.join(BASE_DIR, "submission_transformer_fin.csv")

IMG_SIZE = 224
MAX_FRAMES = 64   # cap de sécurité, cohérent avec max_seq_len (vidéos courtes)

# Device priority: CUDA (NVIDIA) > MPS (Apple Silicon) > CPU
if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

print(f"Using device: {DEVICE}")

# On macOS/Python 3.8+ the DataLoader uses spawn; keep workers at 0 unless the script is properly guarded.
NUM_WORKERS = 0 if platform.system() == "Darwin" else 4

# =========================
# TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# =========================
# VIDEO UTILS
# =========================
def get_frames_every_10(video_path: str, max_frames: Optional[int] = None) -> List:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Impossible d'ouvrir {video_path}")

    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not hasattr(get_frames_every_10, "_printed"):
        print(f"[INFO] Nombre total de frames dans la première vidéo : {length}")
        get_frames_every_10._printed = True

    indices = list(range(0, max(length, 1), 10))
    if max_frames is not None:
        indices = indices[:max_frames]

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    # Fallback: if nothing was read, try the middle frame
    if len(frames) == 0:
        cap = cv2.VideoCapture(video_path)
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        mid = max(length // 2, 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise ValueError(f"Impossible de lire {video_path}")
        frames = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)]

    return frames

# =========================
# MODEL: ResNet (encoder) + Transformer Encoder (attention) + Binary head (one logit per video)
# =========================
class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding.

    Input/Output shape:
      x: (B, S, D)
    """

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)  # (max_len, D)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(500.0) / d_model)
        )  # (D/2,)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, D)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, D)
        S = x.size(1)
        return x + self.pe[:, :S, :]


class ResNetTransformerClassifier(nn.Module):
    """Video-level binary classifier using attention (Transformer).

    Input:
      x: (B, T, C, H, W)
      lengths (optional): (B,) valid sequence lengths (<= T)

    Output:
      logits: (B, 1)
    """

    def __init__(
        self,
        encoder: nn.Module,
        cnn_feature_dim: int,
        nhead: int = 4,
        num_layers: int = 1,
        dim_feedforward: int = 1024,
        dropout: float = 0.2,
        max_seq_len: int = 64,
        use_cls_token: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.cnn_feature_dim = cnn_feature_dim
        self.max_seq_len = max_seq_len
        self.use_cls_token = use_cls_token

        self.pos_enc = PositionalEncoding(
            d_model=cnn_feature_dim,
            max_len=max_seq_len + (1 if use_cls_token else 0),
        )

        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, cnn_feature_dim))
        else:
            self.cls_token = None

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cnn_feature_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.classifier = nn.Linear(cnn_feature_dim, 1)

        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        x_flat = x.view(B * T, C, H, W)
        feat_flat = self.encoder(x_flat)  # (B*T, D)
        feat_seq = feat_flat.view(B, T, self.cnn_feature_dim)  # (B, T, D)

        if lengths is not None:
            lengths = lengths.to(x.device)
            pad_mask = torch.arange(T, device=x.device).unsqueeze(0) >= lengths.unsqueeze(1)
        else:
            pad_mask = torch.zeros(B, T, device=x.device, dtype=torch.bool)

        if self.use_cls_token:
            cls = self.cls_token.expand(B, -1, -1)
            seq = torch.cat([cls, feat_seq], dim=1)
            cls_mask = torch.zeros(B, 1, device=x.device, dtype=torch.bool)
            key_padding_mask = torch.cat([cls_mask, pad_mask], dim=1)
        else:
            seq = feat_seq
            key_padding_mask = pad_mask

        seq = self.pos_enc(seq)
        out = self.transformer(seq, src_key_padding_mask=key_padding_mask)

        if self.use_cls_token:
            video_repr = out[:, 0, :]
        else:
            valid_mask = (~key_padding_mask).unsqueeze(-1).float()
            summed = (out * valid_mask).sum(dim=1)
            denom = valid_mask.sum(dim=1).clamp_min(1.0)
            video_repr = summed / denom

        logits = self.classifier(video_repr)
        return logits


class CNNEncoder(nn.Module):
    """Wrap backbone to make explicit that output is (N, D)."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def build_model() -> ResNetTransformerClassifier:
    """Build the exact same model as in training and load the checkpoint."""
    # CNN encoder: ResNet18 backbone without final FC
    weights = models.ResNet18_Weights.DEFAULT
    backbone = models.resnet18(weights=weights)
    D = backbone.fc.in_features
    backbone.fc = nn.Identity()

    encoder = CNNEncoder(backbone).to(DEVICE)

    model = ResNetTransformerClassifier(
        encoder=encoder,
        cnn_feature_dim=D,
        nhead=4 if D % 4 == 0 else 1,
        num_layers=1,
        dim_feedforward=1024,
        dropout=0.2,
        max_seq_len=64,
        use_cls_token=True,
    ).to(DEVICE)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    # Support either a raw state_dict or a dict containing it
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)

    model.eval()
    return model

# =========================
# INFERENCE
# =========================

def main() -> None:
    model = build_model()

    if not os.path.exists(TEST_DIR):
        raise RuntimeError(f"Test directory not found: {TEST_DIR}")

    video_files = [
        os.path.join(TEST_DIR, f)
        for f in sorted(os.listdir(TEST_DIR))
        if f.lower().endswith(".mp4")
    ]

    if len(video_files) == 0:
        print(f"[WARN] No .mp4 found in {TEST_DIR}. Nothing to infer.")
        return

    rows = []

    with torch.no_grad():
        for video_path in tqdm(video_files, desc="Inference"):
            frames = get_frames_every_10(video_path, MAX_FRAMES)
            frames = [transform(fr) for fr in frames]

            # (1, T, C, H, W)
            seq = torch.stack(frames, dim=0).unsqueeze(0).to(DEVICE)
            lengths = torch.tensor([seq.size(1)], dtype=torch.long, device=DEVICE)

            logits = model(seq, lengths=lengths)          # (1, 1)
            prob = torch.sigmoid(logits).item()
            pred = 1 if prob >= 0.5 else 0

            vid_id = os.path.splitext(os.path.basename(video_path))[0]
            rows.append([vid_id, int(pred)])

    # =========================
    # WRITE CSV
    # =========================
    with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["vid_id", "label"])
        for vid_id, label in rows:
            writer.writerow([vid_id, label])

    print(f"Saved submission file to: {OUTPUT_CSV} ✔")


if __name__ == "__main__":
    torch.multiprocessing.freeze_support()
    main()
