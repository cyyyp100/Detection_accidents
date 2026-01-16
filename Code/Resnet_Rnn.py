import os
import platform
import cv2
import torch
import random
import numpy as np
from tqdm import tqdm
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from typing import Optional
from torch.nn.utils.rnn import pack_padded_sequence

# =========================
# CONFIG
# =========================
# Resolve paths relative to this file so you can run the script from anywhere.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, "data", "train-data")
# Unlabeled test videos live directly inside this folder (no pos/neg subfolders)
TEST_DIR  = os.path.join(BASE_DIR, "data", "test-data")
BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-4
IMG_SIZE = 224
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
def get_middle_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    mid = length // 2

    cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise ValueError(f"Impossible de lire {video_path}")

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame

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
        frame = get_middle_frame(video_path)

        if self.transform:
            frame = self.transform(frame)

        return frame, label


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
        frame = get_middle_frame(video_path)

        if self.transform:
            frame = self.transform(frame)

        return frame, video_path


# =========================
# MODEL: ResNet (encoder) + LSTM + Binary head (one logit per video)
# =========================
class ResNetLSTMClassifier(nn.Module):
    """Video-level binary classifier.

    Assumptions:
      - `self.encoder` is a CNN/ResNet-like module applied frame-by-frame with shared weights.
      - `self.encoder` returns a tensor of shape (B*T, D) where:
          B = batch_size, T = sequence_length, D = cnn_feature_dim.

    Input:
      x: (B, T, C, H, W)  # frames already sub-sampled upstream (1 frame every 100 original frames)
      lengths (optional): (B,) valid sequence lengths (<= T) for variable-length support.

    Output:
      logits: (B, 1)  # one logit per video
    """

    def __init__(
        self,
        encoder: nn.Module,
        cnn_feature_dim: int,
        lstm_hidden_size: int = 256,
        lstm_num_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.encoder = encoder
        self.cnn_feature_dim = cnn_feature_dim
        self.lstm_hidden_size = lstm_hidden_size
        self.lstm_num_layers = lstm_num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # batch_first=True so LSTM input is (B, T, D)
        # dropout is only applied when num_layers > 1 (PyTorch behavior)
        self.lstm = nn.LSTM(
            input_size=cnn_feature_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if lstm_num_layers > 1 else 0.0,
        )

        # Video-level classifier head -> one logit
        self.classifier = nn.Linear(lstm_hidden_size * self.num_directions, 1)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape

        # Flatten time into batch so encoder runs frame-by-frame with shared weights.
        x_flat = x.view(B * T, C, H, W)                 # (B*T, C, H, W)

        # Encoder returns per-frame features.
        feat_flat = self.encoder(x_flat)                # (B*T, D)

        # Restore temporal dimension.
        feat_seq = feat_flat.view(B, T, self.cnn_feature_dim)  # (B, T, D)

        if lengths is not None:
            # Variable-length support: pack to ignore padded timesteps.
            lengths_cpu = lengths.detach().cpu()
            packed = pack_padded_sequence(
                feat_seq, lengths_cpu, batch_first=True, enforce_sorted=False
            )
            _, (h_n, _) = self.lstm(packed)
        else:
            # Fixed-length: run directly.
            _, (h_n, _) = self.lstm(feat_seq)

        # h_n: (num_layers * num_directions, B, hidden_size)
        # Reshape to get last layer's hidden states.
        h_n = h_n.view(self.lstm_num_layers, self.num_directions, B, self.lstm_hidden_size)
        last_layer_h = h_n[-1]  # (num_directions, B, hidden_size)

        if self.bidirectional:
            # Concatenate forward/backward hidden states for last layer.
            video_repr = torch.cat([last_layer_h[0], last_layer_h[1]], dim=-1)  # (B, 2*hidden)
        else:
            video_repr = last_layer_h[0]  # (B, hidden)

        logits = self.classifier(video_repr)  # (B, 1)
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
    model = ResNetLSTMClassifier(
        encoder=encoder,
        cnn_feature_dim=D,
        lstm_hidden_size=64,
        lstm_num_layers=2,
        bidirectional=True,
        dropout=0.1,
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


def main() -> None:
    # =========================
    # TRANSFORMS
    # =========================
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225]
        )
    ])

    # =========================
    # DATA LOADERS
    # =========================
    train_dataset = LabeledVideoFrameDataset(TRAIN_DIR, transform)
    test_dataset  = UnlabeledVideoFrameDataset(TEST_DIR, transform)

    if len(train_dataset) == 0:
        raise RuntimeError(
            f"No training videos found. Expected .mp4 under: {TRAIN_DIR}/neg and {TRAIN_DIR}/pos"
        )

    if len(test_dataset) == 0:
        print(
            f"[WARN] No test videos found in {TEST_DIR}. Put unlabeled .mp4 directly in this folder."
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )

    # Inference: no shuffling.
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    # =========================
    # MODEL
    # =========================
    # torchvision>=0.13 deprecates `pretrained=True`
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(DEVICE)

    # =========================
    # TRAINING SETUP
    # =========================
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # =========================
    # TRAIN LOOP
    # =========================
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        print(f"Train Loss: {running_loss:.4f} | Train Acc: {train_acc:.4f}")

        # =========================
        # INFERENCE (UNLABELED TEST SET)
        # =========================
        # Writing predictions every epoch creates/overwrites a file each time.
        # We only export predictions after the LAST epoch.
        if epoch == EPOCHS - 1:
            model.eval()

            if len(test_dataset) > 0:
                all_paths = []
                all_preds = []
                all_probs = []

                with torch.no_grad():
                    for imgs, paths in test_loader:
                        imgs = imgs.to(DEVICE)
                        outputs = model(imgs)
                        probs = torch.softmax(outputs, dim=1)
                        preds = torch.argmax(probs, dim=1)

                        all_paths.extend(list(paths))
                        all_preds.extend(preds.cpu().numpy().tolist())
                        all_probs.extend(probs.cpu().numpy().tolist())

                out_csv = os.path.join(BASE_DIR, "test_predictions_CNN_RNN.csv")
                with open(out_csv, "w", encoding="utf-8") as f:
                    f.write("video_path,pred_label,prob_neg,prob_pos\n")
                    for pth, pr, prb in zip(all_paths, all_preds, all_probs):
                        f.write(
                            f"{pth},{'pos' if pr == 1 else 'neg'},{prb[0]:.6f},{prb[1]:.6f}\n"
                        )

                print(f"Saved test predictions to: {out_csv}\n")
            else:
                print("[INFO] Skipping test inference (no test videos found).\n")

    # =========================
    # SAVE MODEL
    # =========================
    torch.save(model.state_dict(), os.path.join(BASE_DIR, "accident_classifier.pth"))
    print("Modèle sauvegardé ✔")


if __name__ == "__main__":
    # Required on macOS/Windows when using DataLoader with multiprocessing (spawn)
    torch.multiprocessing.freeze_support()
    main()
