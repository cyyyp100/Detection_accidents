import os
import platform
import cv2
import torch
import random
import numpy as np
import math
from tqdm import tqdm
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import models, transforms
from torchvision.transforms import functional as TF
from torch.optim.lr_scheduler import OneCycleLR
from typing import Optional

# =========================
# CONFIG
# =========================
# Resolve paths relative to this file so you can run the script from anywhere.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, "data", "train-data")
# Unlabeled test videos live directly inside this folder (no pos/neg subfolders)
TEST_DIR  = os.path.join(BASE_DIR, "data", "test-data")
BATCH_SIZE = 16
EPOCHS = 5
LR = 1e-4
IMG_SIZE = 224
# Validation split and seed for reproducibility
VAL_SPLIT = 0.2
SEED = 42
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
# UTILS
# =========================
def get_frames_uniform(
    video_path: str,
    num_frames: int = 16,
    clip_count: int = 1,
    temporal_jitter: int = 0,
):
    """
    Uniform sampling: returns a list of RGB frames of length (clip_count * num_frames).
    - clip_count=1: sample over full video
    - clip_count=3: sample 3 clips (start/middle/end)
    - temporal_jitter: shifts indices (+/- jitter) for test-time augmentation
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Impossible d'ouvrir {video_path}")

    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if length <= 0:
        cap.release()
        raise ValueError(f"Vidéo vide ou illisible: {video_path}")

    # define clip ranges
    if clip_count <= 1:
        clip_ranges = [(0, length - 1)]
    else:
        # 3 clips: [0..1/3], [1/3..2/3], [2/3..end]
        thirds = [0, length // 3, (2 * length) // 3, length - 1]
        clip_ranges = [(thirds[i], thirds[i + 1]) for i in range(clip_count)]
        # if clip_count != 3, spread evenly
        if clip_count != 3:
            clip_ranges = []
            for k in range(clip_count):
                a = int((k / clip_count) * (length - 1))
                b = int(((k + 1) / clip_count) * (length - 1))
                clip_ranges.append((a, max(a, b)))

    frames = []
    rng = np.random.default_rng(SEED)

    for (start, end) in clip_ranges:
        if end <= start:
            idxs = [start] * num_frames
        else:
            idxs = np.linspace(start, end, num_frames).astype(int).tolist()

        if temporal_jitter != 0:
            # jitter each index a bit, clipped to [0, length-1]
            jitter = rng.integers(-temporal_jitter, temporal_jitter + 1, size=len(idxs))
            idxs = np.clip(np.array(idxs) + jitter, 0, length - 1).tolist()

        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret:
                # fallback: read nearest valid frame
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(length - 1, int(idx) - 1)))
                ret, frame = cap.read()
                if not ret:
                    continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

    cap.release()

    # final fallback: at least one frame
    if len(frames) == 0:
        raise ValueError(f"Impossible de lire des frames dans {video_path}")

    return frames


class VideoSafeTransform:
    """
    Apply SAME random crop/flip/jitter parameters to all frames of a video.
    Returns list of tensors.
    """

    def __init__(self, img_size=224, train=True):
        self.img_size = img_size
        self.train = train

        # Normalization ImageNet
        self.mean = [0.485, 0.456, 0.406]
        self.std  = [0.229, 0.224, 0.225]

    def __call__(self, frames_rgb_list):
        # frames_rgb_list: list[np.ndarray] RGB HWC
        # Convert first frame to PIL to sample params
        pil0 = transforms.ToPILImage()(frames_rgb_list[0])

        if self.train:
            # Sample crop params once
            i, j, h, w = transforms.RandomResizedCrop.get_params(
                pil0, scale=(0.8, 1.0), ratio=(3/4, 4/3)
            )
            do_flip = (random.random() < 0.5)

            # color jitter sampled once
            cj = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)
            # We'll apply cj via PIL transform (deterministic per call for same pil)
            # NOTE: This still uses randomness internally once per call (good: shared across frames)
        else:
            i = j = h = w = None
            do_flip = False
            cj = None

        out = []
        for fr in frames_rgb_list:
            pil = transforms.ToPILImage()(fr)

            if self.train:
                pil = TF.resized_crop(pil, i, j, h, w, (self.img_size, self.img_size))
                if do_flip:
                    pil = TF.hflip(pil)
                pil = cj(pil)
            else:
                pil = TF.resize(pil, (self.img_size, self.img_size))

            ten = TF.to_tensor(pil)
            ten = TF.normalize(ten, mean=self.mean, std=self.std)
            out.append(ten)

        return out
# =========================
# DATASETS
# =========================
class LabeledVideoFrameDataset(Dataset):
    """Train/val dataset.

    Expects:
      root_dir/neg/*.mp4
      root_dir/pos/*.mp4
    Returns (frame, label).
    """

    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.transform = transform

        for label, cls in enumerate(["neg", "pos"]):
            cls_dir = os.path.join(root_dir, cls)
            if not os.path.exists(cls_dir):
                continue

            for vid in os.listdir(cls_dir):
                if vid.lower().endswith(".mp4"):
                    self.samples.append((os.path.join(cls_dir, vid), label))

        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]

        # 16 frames uniformes + 1 clip (train) -> rapide et solide
        frames = get_frames_uniform(video_path, num_frames=16, clip_count=1, temporal_jitter=0)

        if self.transform:
            frames = self.transform(frames)  # <-- transform prend une LISTE de frames

        seq = torch.stack(frames, dim=0)  # (T, C, H, W)
        length = seq.size(0)
        return seq, length, label


class UnlabeledVideoFrameDataset(Dataset):
    """Inference dataset.

    Expects videos directly under root_dir (no pos/neg subfolders).
    Returns (frame, video_path) so we can export predictions.
    """

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform

        if not os.path.exists(root_dir):
            self.video_paths = []
        else:
            self.video_paths = [
                os.path.join(root_dir, f)
                for f in sorted(os.listdir(root_dir))
                if f.lower().endswith(".mp4")
            ]

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        video_path = self.video_paths[idx]

        frames = get_frames_uniform(video_path, num_frames=16, clip_count=1, temporal_jitter=0)

        if self.transform:
            frames = self.transform(frames)

        seq = torch.stack(frames, dim=0)
        length = seq.size(0)
        return seq, length, video_path


# =========================
# COLLATE (pad variable-length sequences)
# =========================
def pad_collate_labeled(batch):
    """Batch of (seq, length, label) -> (x, lengths, labels).

    seq: (T, C, H, W)
    x:   (B, T_max, C, H, W)
    """
    seqs, lengths, labels = zip(*batch)
    lengths = torch.tensor(lengths, dtype=torch.long)                 # (B,)
    labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)   # (B, 1)

    B = len(seqs)
    T_max = int(max(lengths).item())
    C, H, W = seqs[0].shape[1:]

    x = torch.zeros(B, T_max, C, H, W, dtype=seqs[0].dtype)
    for i, seq in enumerate(seqs):
        T = seq.size(0)
        x[i, :T] = seq

    return x, lengths, labels


def pad_collate_unlabeled(batch):
    """Batch of (seq, length, path) -> (x, lengths, paths)."""
    seqs, lengths, paths = zip(*batch)
    lengths = torch.tensor(lengths, dtype=torch.long)  # (B,)

    B = len(seqs)
    T_max = int(max(lengths).item())
    C, H, W = seqs[0].shape[1:]

    x = torch.zeros(B, T_max, C, H, W, dtype=seqs[0].dtype)
    for i, seq in enumerate(seqs):
        T = seq.size(0)
        x[i, :T] = seq

    return x, lengths, list(paths)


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
    """Video-level binary classifier using attention (Transformer) instead of LSTM.

    Assumptions:
      - `self.encoder` is a CNN/ResNet-like module applied frame-by-frame with shared weights.
      - `self.encoder` returns a tensor of shape (B*T, D) where:
          B = batch_size, T = sequence_length, D = cnn_feature_dim.

    Input:
      x: (B, T, C, H, W)  # frames already sub-sampled upstream (1 frame every 5 original frames)
      lengths (optional): (B,) valid sequence lengths (<= T) for variable-length support.

    Output:
      logits: (B, 1)  # one logit per video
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

        # Positional encoding for sequence (attention needs order information)
        self.pos_enc = PositionalEncoding(d_model=cnn_feature_dim, max_len=max_seq_len + (1 if use_cls_token else 0))

        # Optional learnable [CLS] token to aggregate sequence to one vector
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, cnn_feature_dim))  # (1, 1, D)
        else:
            self.cls_token = None

        # Transformer encoder (batch_first=True => input (B, S, D))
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

        # Video-level classifier head -> one logit
        self.classifier = nn.Linear(cnn_feature_dim, 1)

        # Init CLS token if used
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape

        # Flatten time into batch so encoder runs frame-by-frame with shared weights.
        x_flat = x.view(B * T, C, H, W)                      # (B*T, C, H, W)

        # Encoder returns per-frame features.
        feat_flat = self.encoder(x_flat)                     # (B*T, D)

        # Restore temporal dimension.
        feat_seq = feat_flat.view(B, T, self.cnn_feature_dim) # (B, T, D)

        # Build key padding mask for variable lengths.
        # Transformer expects: True for positions that should be masked (i.e., padded).
        if lengths is not None:
            lengths = lengths.to(x.device)
            pad_mask = torch.arange(T, device=x.device).unsqueeze(0) >= lengths.unsqueeze(1)  # (B, T)
        else:
            pad_mask = torch.zeros(B, T, device=x.device, dtype=torch.bool)  # (B, T)

        # Optionally prepend [CLS]
        if self.use_cls_token:
            cls = self.cls_token.expand(B, -1, -1)            # (B, 1, D)
            seq = torch.cat([cls, feat_seq], dim=1)           # (B, T+1, D)
            # pad_mask must also be extended (CLS is never masked)
            cls_mask = torch.zeros(B, 1, device=x.device, dtype=torch.bool)  # (B, 1)
            key_padding_mask = torch.cat([cls_mask, pad_mask], dim=1)        # (B, T+1)
        else:
            seq = feat_seq                                     # (B, T, D)
            key_padding_mask = pad_mask                        # (B, T)

        # Add positional encoding
        seq = self.pos_enc(seq)                                # (B, S, D)

        # Transformer encoder
        out = self.transformer(seq, src_key_padding_mask=key_padding_mask)  # (B, S, D)

        # Aggregate to one vector per video
        if self.use_cls_token:
            video_repr = out[:, 0, :]                          # (B, D)
        else:
            # Masked mean over valid timesteps (ignoring pads)
            # out: (B, T, D), key_padding_mask: (B, T)
            valid_mask = (~key_padding_mask).unsqueeze(-1).float()           # (B, T, 1)
            summed = (out * valid_mask).sum(dim=1)                           # (B, D)
            denom = valid_mask.sum(dim=1).clamp_min(1.0)                     # (B, 1)
            video_repr = summed / denom                                      # (B, D)

        logits = self.classifier(video_repr)                   # (B, 1)
        return logits


# =========================
# EXAMPLE CALL (dummy)
# =========================
def _example_resnet_lstm_call() -> None:
    """Minimal executable example with a dummy encoder that outputs (B*T, D)."""
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))

    B, T, C, H, W = 2, 5, 3, 224, 224
    D = 128

    # Dummy encoder: (B*T, C, H, W) -> (B*T, D)
    class DummyEncoder(nn.Module):
        def __init__(self, out_dim: int):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.proj = nn.Linear(C, out_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (N, C, H, W)
            x = self.pool(x).squeeze(-1).squeeze(-1)  # (N, C)
            return self.proj(x)                        # (N, D)

    encoder = DummyEncoder(out_dim=D).to(device)
    model = ResNetTransformerClassifier(
        encoder=encoder,
        cnn_feature_dim=D,
        nhead=8,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.1,
        max_seq_len=64,
        use_cls_token=True,
    ).to(device)

    # Fake input video batch: (B, T, C, H, W)
    x = torch.randn(B, T, C, H, W, device=device)
    lengths = torch.tensor([T, T - 2], dtype=torch.long, device=device)

    logits = model(x, lengths=lengths)  # (B, 1)
    loss = nn.BCEWithLogitsLoss()(logits, torch.tensor([[1.0], [0.0]], device=device))

    print("logits shape:", logits.shape)
    print("loss:", float(loss.item()))


# NOTE: Not executed by default to avoid interfering with the existing training script.
# Uncomment to run the example:
# _example_resnet_lstm_call()

def find_best_threshold(probs, labels):
    """
    Find threshold that maximizes F1 on validation.
    probs, labels: 1D numpy arrays
    """
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 19):
        preds = (probs >= t).astype(np.int32)
        tp = ((preds == 1) & (labels == 1)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        fn = ((preds == 0) & (labels == 1)).sum()
        precision = tp / max(1, (tp + fp))
        recall    = tp / max(1, (tp + fn))
        f1 = 0.0 if (precision + recall) == 0 else (2 * precision * recall / (precision + recall))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, best_f1


def main() -> None:
    # =========================
    # TRANSFORMS
    # =========================
    train_transform = VideoSafeTransform(img_size=IMG_SIZE, train=True)
    eval_transform  = VideoSafeTransform(img_size=IMG_SIZE, train=False)

    # =========================
    # DATA LOADERS
    # =========================
    full_train_dataset = LabeledVideoFrameDataset(TRAIN_DIR, transform=train_transform)
    test_dataset       = UnlabeledVideoFrameDataset(TEST_DIR,  transform=eval_transform)

    if len(full_train_dataset) == 0:
        raise RuntimeError(
            f"No training videos found. Expected .mp4 under: {TRAIN_DIR}/neg and {TRAIN_DIR}/pos"
        )

    if len(test_dataset) == 0:
        print(
            f"[WARN] No test videos found in {TEST_DIR}. Put unlabeled .mp4 directly in this folder."
        )

    # Train/Val split (STRATIFIED by label)
    rng = np.random.default_rng(SEED)

    # Extract labels from the dataset's internal samples list: (video_path, label)
    all_labels = [lbl for _, lbl in full_train_dataset.samples]
    n_total = len(all_labels)
    n_val = max(1, int(n_total * VAL_SPLIT))

    # Group indices by class
    class_to_indices = {}
    for i, lbl in enumerate(all_labels):
        class_to_indices.setdefault(int(lbl), []).append(i)

    # Shuffle indices within each class
    for lbl, idxs in class_to_indices.items():
        rng.shuffle(idxs)

    # Allocate validation counts proportionally per class
    val_indices = []
    for lbl, idxs in class_to_indices.items():
        n_lbl = len(idxs)
        # proportional allocation (at least 1 if class exists and we can afford it)
        n_val_lbl = int(round(n_lbl * VAL_SPLIT))
        if n_val_lbl == 0 and n_lbl > 0 and n_val > 0:
            n_val_lbl = 1
        n_val_lbl = min(n_val_lbl, n_lbl)
        val_indices.extend(idxs[:n_val_lbl])

    # Adjust to match the exact n_val (in case rounding overshoots/undershoots)
    if len(val_indices) > n_val:
        rng.shuffle(val_indices)
        val_indices = val_indices[:n_val]
    elif len(val_indices) < n_val:
        # Fill remaining val slots from the remaining pool (largest classes first)
        remaining = []
        val_set = set(val_indices)
        for lbl, idxs in class_to_indices.items():
            remaining.extend([i for i in idxs if i not in val_set])
        rng.shuffle(remaining)
        need = n_val - len(val_indices)
        val_indices.extend(remaining[:need])

    val_set = set(val_indices)
    train_indices = [i for i in range(n_total) if i not in val_set]

    # Dataset "train" avec augmentations
    train_base = LabeledVideoFrameDataset(TRAIN_DIR, transform=train_transform)
    train_base.samples = full_train_dataset.samples  # réutilise la même liste

    # Dataset "val" sans augmentations
    val_base = LabeledVideoFrameDataset(TRAIN_DIR, transform=eval_transform)
    val_base.samples = full_train_dataset.samples

    train_dataset = Subset(train_base, train_indices)
    val_dataset   = Subset(val_base,   val_indices)

    # (Optional) Print split stats
    def _count_labels(idxs):
        c0 = 0
        c1 = 0
        for i in idxs:
            if int(all_labels[i]) == 0:
                c0 += 1
            else:
                c1 += 1
        return c0, c1

    tr0, tr1 = _count_labels(train_indices)
    va0, va1 = _count_labels(val_indices)
    print(f"[INFO] Stratified split -> train: {len(train_indices)} (neg={tr0}, pos={tr1}) | val: {len(val_indices)} (neg={va0}, pos={va1})")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=pad_collate_labeled,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=pad_collate_labeled,
    )

    # Inference: no shuffling.
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=pad_collate_unlabeled,
    )

    # =========================
    # MODEL (CNN encoder -> Transformer -> 1 logit per video)
    # =========================
    # CNN encoder: ResNet18 backbone without final FC, returns (B*T, D)
    weights = models.ResNet18_Weights.DEFAULT
    backbone = models.resnet18(weights=weights)
    D = backbone.fc.in_features
    backbone.fc = nn.Identity()  # forward -> (N, D)

    class CNNEncoder(nn.Module):
        """Wrap backbone to make explicit that output is (N, D)."""
        def __init__(self, backbone: nn.Module):
            super().__init__()
            self.backbone = backbone

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.backbone(x)  # (N, D)

    encoder = CNNEncoder(backbone).to(DEVICE)

    model = ResNetTransformerClassifier(
        encoder=encoder,
        cnn_feature_dim=D,
        nhead=4 if D % 4 == 0 else 3,
        num_layers=1,
        dim_feedforward=1024,
        dropout=0.2,
        max_seq_len=64,
        use_cls_token=True,
    ).to(DEVICE)

    # Phase 1: freeze backbone
    for p in backbone.parameters():
        p.requires_grad = False

    # Keep transformer + classifier trainable
    for p in model.transformer.parameters():
        p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True
    if model.cls_token is not None:
        model.cls_token.requires_grad = True

    # =========================
    # TRAINING SETUP
    # =========================
    # Compute pos_weight = n_neg / n_pos on TRAIN split
    n_pos = sum(1 for i in train_indices if int(all_labels[i]) == 1)
    n_neg = sum(1 for i in train_indices if int(all_labels[i]) == 0)
    pos_weight_value = (n_neg / max(1, n_pos))
    pos_weight = torch.tensor([pos_weight_value], device=DEVICE)
    print(f"[INFO] pos_weight = {pos_weight_value:.4f} (neg={n_neg}, pos={n_pos})")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    steps_per_epoch = max(1, len(train_loader))
    scheduler = OneCycleLR(
        optimizer,
        max_lr=LR,
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS,
        pct_start=0.1,
        anneal_strategy="cos",
    )


 

    # =========================
    # TRAIN LOOP
    # =========================
    for epoch in range(EPOCHS):
        # Phase 2: unfreeze last block after 2 epochs
        if epoch == 2:
            for p in backbone.layer4.parameters():
                p.requires_grad = True
            # Optionnel: LR plus petit pour backbone
            for param_group in optimizer.param_groups:
                param_group["lr"] = LR * 0.5
            print("[INFO] Unfroze backbone.layer4")

        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for imgs, lengths, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            imgs, lengths, labels = imgs.to(DEVICE), lengths.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = model(imgs, lengths=lengths)          # (B, 1)
            loss = criterion(logits, labels)               # scalar
            loss.backward()
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            probs = torch.sigmoid(logits)                  # (B, 1)
            preds = (probs >= 0.5).long()                  # (B, 1)
            correct += (preds.view(-1) == labels.long().view(-1)).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        print(f"Train Loss: {running_loss:.4f} | Train Acc: {train_acc:.4f}")

        # =========================
        # VALIDATION
        # =========================
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_probs_all = []
        val_labels_all = []

        with torch.no_grad():
            for imgs, lengths, labels in val_loader:
                imgs, lengths, labels = imgs.to(DEVICE), lengths.to(DEVICE), labels.to(DEVICE)

                logits = model(imgs, lengths=lengths)      # (B, 1)
                loss = criterion(logits, labels)
                val_loss += float(loss.item())

                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).long()
                val_correct += (preds.view(-1) == labels.long().view(-1)).sum().item()
                val_total += labels.size(0)

                val_probs_all.extend(probs.view(-1).cpu().numpy().tolist())
                val_labels_all.extend(labels.view(-1).cpu().numpy().tolist())

        val_acc = (val_correct / val_total) if val_total > 0 else 0.0
        avg_val_loss = val_loss / max(1, len(val_loader))
        print(f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.4f}")

        # Best threshold on validation (F1)
        val_probs_np = np.array(val_probs_all, dtype=np.float32)
        val_labels_np = np.array(val_labels_all, dtype=np.int32)
        best_t, best_f1 = find_best_threshold(val_probs_np, val_labels_np)
        print(f"[INFO] Best val threshold (F1) = {best_t:.2f} | F1={best_f1:.4f}")

        # Back to train mode for next epoch (if any)
        model.train()

        # =========================
        # INFERENCE (UNLABELED TEST SET)
        # =========================
        # Writing predictions every epoch creates/overwrites a file each time.
        # We only export predictions after the LAST epoch.
        if epoch == EPOCHS - 1:
            if len(test_dataset) > 0:
                all_paths = []
                all_preds = []
                all_probs = []

                threshold = best_t if "best_t" in locals() else 0.5

                with torch.no_grad():
                    for imgs, lengths, paths in test_loader:
                        imgs = imgs.to(DEVICE)
                        lengths = lengths.to(DEVICE)

                        logits = model(imgs, lengths=lengths)   # (B, 1)

                        probs = torch.sigmoid(logits)               # (B, 1)
                        preds = (probs >= threshold).long().view(-1)  # (B,)

                        all_paths.extend(list(paths))
                        all_preds.extend(preds.cpu().numpy().tolist())
                        all_probs.extend(probs.view(-1).cpu().numpy().tolist())

                out_csv = os.path.join(BASE_DIR, "test_predictions_Transformer.csv")
                with open(out_csv, "w", encoding="utf-8") as f:
                    f.write("video_path,pred_label,prob_pos\n")
                    for pth, pr, prb in zip(all_paths, all_preds, all_probs):
                        f.write(f"{pth},{'pos' if pr == 1 else 'neg'},{prb:.6f}\n")

                print(f"Saved test predictions to: {out_csv}\n")
            else:
                print("[INFO] Skipping test inference (no test videos found).\n")

    # =========================
    # SAVE MODEL
    # =========================
    torch.save(model.state_dict(), os.path.join(BASE_DIR, "accident_cnn_transformer.pth"))
    print("Modèle sauvegardé ✔")


if __name__ == "__main__":
    # Required on macOS/Windows when using DataLoader with multiprocessing (spawn)
    torch.multiprocessing.freeze_support()
    main()