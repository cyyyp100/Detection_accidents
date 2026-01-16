# ============================================================
# CPU-OPTIMIZED ResNet18 + Transformer VIDEO CLASSIFIER
# ============================================================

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
# GLOBAL CPU OPTIMIZATIONS
# =========================
torch.set_num_threads(os.cpu_count())
torch.backends.mkldnn.enabled = True

# =========================
# CONFIG
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, "data", "train-data")
TEST_DIR  = os.path.join(BASE_DIR, "data", "test-data")

BATCH_SIZE = 16
EPOCHS = 15
LR = 1e-4
IMG_SIZE = 224
VAL_SPLIT = 0.2
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Device (CUDA only if NVIDIA, sinon MPS ou CPU)
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"[INFO] Using device: {DEVICE}")

# DataLoader workers
NUM_WORKERS = (
    0 if platform.system() == "Darwin"
    else max(2, os.cpu_count() // 2)
)

# =========================
# FRAME SAMPLING
# =========================
def get_frames_uniform(video_path, num_frames=16):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(video_path)

    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(0, length - 1), num_frames).astype(int)

    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()
    return frames

# =========================
# TRANSFORMS (SAFE VIDEO)
# =========================
class VideoSafeTransform:
    def __init__(self, img_size=224, train=True):
        self.img_size = img_size
        self.train = train
        self.mean = [0.485, 0.456, 0.406]
        self.std  = [0.229, 0.224, 0.225]

    def __call__(self, frames):
        pil0 = transforms.ToPILImage()(frames[0])

        if self.train:
            i, j, h, w = transforms.RandomResizedCrop.get_params(
                pil0, scale=(0.8, 1.0), ratio=(3/4, 4/3)
            )
            do_flip = random.random() < 0.5
            cj = transforms.ColorJitter(0.2, 0.2, 0.2, 0.02)
        else:
            i = j = h = w = None
            do_flip = False
            cj = None

        out = []
        for fr in frames:
            pil = transforms.ToPILImage()(fr)
            if self.train:
                pil = TF.resized_crop(pil, i, j, h, w, (self.img_size, self.img_size))
                if do_flip:
                    pil = TF.hflip(pil)
                pil = cj(pil)
            else:
                pil = TF.resize(pil, (self.img_size, self.img_size))

            ten = TF.normalize(TF.to_tensor(pil), self.mean, self.std)
            out.append(ten)

        return out

# =========================
# DATASETS
# =========================
class LabeledVideoDataset(Dataset):
    def __init__(self, root_dir, transform):
        self.samples = []
        self.transform = transform
        for label, cls in enumerate(["neg", "pos"]):
            d = os.path.join(root_dir, cls)
            if not os.path.exists(d):
                continue
            for f in os.listdir(d):
                if f.endswith(".mp4"):
                    self.samples.append((os.path.join(d, f), label))
        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        frames = get_frames_uniform(path)
        frames = self.transform(frames)
        x = torch.stack(frames)
        return x, x.size(0), torch.tensor([label], dtype=torch.float32)

# =========================
# COLLATE
# =========================
def pad_collate(batch):
    xs, lens, ys = zip(*batch)
    lens = torch.tensor(lens)
    ys = torch.cat(ys)

    B = len(xs)
    T = max(lens)
    C, H, W = xs[0].shape[1:]

    out = torch.zeros(B, T, C, H, W)
    for i, x in enumerate(xs):
        out[i, :x.size(0)] = x

    return out, lens, ys.unsqueeze(1)

# =========================
# MODEL
# =========================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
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
        layer = nn.TransformerEncoderLayer(D, 4, 1024, batch_first=True)
        self.tr = nn.TransformerEncoder(layer, 1)
        self.head = nn.Linear(D, 1)

    def forward(self, x, lengths):
        B, T, C, H, W = x.shape
        x = self.encoder(x.view(B*T, C, H, W)).view(B, T, -1)
        x = self.pos(x)
        x = self.tr(x)
        return self.head(x.mean(dim=1))

# =========================
# TRAIN
# =========================
def main():
    train_tf = VideoSafeTransform(train=True)
    val_tf   = VideoSafeTransform(train=False)

    full = LabeledVideoDataset(TRAIN_DIR, train_tf)
    labels = [l for _, l in full.samples]

    idx = np.arange(len(full))
    np.random.shuffle(idx)
    split = int(len(idx) * (1 - VAL_SPLIT))
    tr_idx, va_idx = idx[:split], idx[split:]

    train_ds = Subset(full, tr_idx)
    val_ds   = Subset(LabeledVideoDataset(TRAIN_DIR, val_tf), va_idx)

    train_dl = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=pad_collate,
        persistent_workers=(NUM_WORKERS > 0),
    )

    val_dl = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=pad_collate,
        persistent_workers=(NUM_WORKERS > 0),
    )


    model = VideoModel().to(DEVICE)

    for p in model.encoder.parameters():
        p.requires_grad = False

    n_pos = sum(labels[i] for i in tr_idx)
    n_neg = len(tr_idx) - n_pos
    pos_weight = torch.tensor([n_neg / max(1, n_pos)], device=DEVICE)

    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), LR)
    sched = OneCycleLR(opt, LR, epochs=EPOCHS, steps_per_epoch=len(train_dl))

    for ep in range(EPOCHS):
        model.train()
        loss_sum = 0

        for x, l, y in tqdm(train_dl, desc=f"Epoch {ep+1}/{EPOCHS}"):
            x, l, y = x.to(DEVICE), l.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            out = model(x, l)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item()

        print(f"Train Loss: {loss_sum/len(train_dl):.4f}")

        model.eval()
        with torch.no_grad():
            acc = 0
            tot = 0
            for x, l, y in val_dl:
                x, l, y = x.to(DEVICE), l.to(DEVICE), y.to(DEVICE)
                p = (torch.sigmoid(model(x, l)) > 0.5).long()
                acc += (p == y.long()).sum().item()
                tot += y.size(0)
        print(f"Val Acc: {acc/tot:.4f}")

    torch.save(model.state_dict(), "model_gpu_transformer.pth")
    print("✔ Modèle sauvegardé")

if __name__ == "__main__":
    main()
