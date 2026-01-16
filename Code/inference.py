import os
import cv2
import csv
import inspect
from typing import List, Optional

import torch
from torch import nn
from torchvision import transforms
from tqdm import tqdm


# CNN+RNN model (optional depending on checkpoint)
try:
    # Assumes CNN_RNN.py is in the same folder as this inference.py
    from CNN_RNN import CNNEncoder, VideoLSTMClassifier
except Exception:
    CNNEncoder = None
    VideoLSTMClassifier = None

from torchvision import models


# =========================
# CONFIG
# =========================
TEST_DIR = "data/test-data"
MODEL_PATH = "accident_classifier_cnn_lstm_stride10.pth"
OUTPUT_CSV = "submission_CNN_RNN.csv"
IMG_SIZE = 224
FRAME_STRIDE = 10
MAX_FRAMES_PER_VIDEO = 200  # set None to disable


# Device priority: CUDA (NVIDIA) > MPS (Apple Silicon) > CPU
if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"


# =========================
# UTILS
# =========================
def sample_frames_every_n(video_path: str, stride: int = FRAME_STRIDE, max_frames: Optional[int] = None) -> List:
    """Read video sequentially and keep 1 frame every `stride` frames.

    Much faster than seeking with cap.set for every index.
    Returns RGB frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Erreur ouverture vidéo {video_path}")

    frames = []
    i = 0
    kept = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if i % stride == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
            kept += 1
            if max_frames is not None and kept >= max_frames:
                break

        i += 1

    cap.release()

    # Fallback: if no frames were read, try the middle frame
    if len(frames) == 0:
        cap = cv2.VideoCapture(video_path)
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        mid = max(length // 2, 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise ValueError(f"Erreur lecture vidéo {video_path}")
        frames = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)]

    return frames


# =========================
# TRANSFORMS
# =========================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225],
    ),
])



# =========================
# LOAD MODEL (auto-detect checkpoint type)
# =========================
state = torch.load(MODEL_PATH, map_location=DEVICE)

# Some checkpoints may be saved as {'state_dict': ...}
if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
    state_dict = state["state_dict"]
else:
    state_dict = state

# Heuristic: CNN+RNN checkpoints contain keys like 'encoder.' and 'rnn.' or 'lstm.' or 'classifier.'
is_cnn_rnn_ckpt = (
    any(k.startswith("encoder.") for k in state_dict.keys())
    or any(k.startswith("rnn.") for k in state_dict.keys())
    or any(k.startswith("lstm.") for k in state_dict.keys())
    or any(k.startswith("classifier.") for k in state_dict.keys())
)

# Heuristic: plain torchvision ResNet checkpoints contain 'conv1.weight' + 'fc.weight'
is_plain_resnet_ckpt = ("conv1.weight" in state_dict) and ("fc.weight" in state_dict)

if is_cnn_rnn_ckpt:
    if CNNEncoder is None or VideoLSTMClassifier is None:
        raise RuntimeError("Checkpoint appears to be CNN+RNN, but CNN_RNN.py could not be imported.")

    encoder = CNNEncoder(pretrained=False)

    # Build kwargs depending on the actual VideoLSTMClassifier signature
    sig = inspect.signature(VideoLSTMClassifier.__init__)
    kwargs = {"encoder": encoder}

    # Common hyperparams (adjust if your training used different values)
    if "hidden_size" in sig.parameters:
        kwargs["hidden_size"] = 256
    if "num_layers" in sig.parameters:
        kwargs["num_layers"] = 1
    if "bidirectional" in sig.parameters:
        kwargs["bidirectional"] = False
    if "dropout" in sig.parameters:
        kwargs["dropout"] = 0.0

    # Older variants may accept rnn_type ("gru"/"lstm")
    if "rnn_type" in sig.parameters:
        kwargs["rnn_type"] = "lstm"

    model = VideoLSTMClassifier(**kwargs).to(DEVICE)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if len(unexpected) > 0:
        print("[WARN] Unexpected keys while loading CNN+RNN:", unexpected)
    if len(missing) > 0:
        print("[WARN] Missing keys while loading CNN+RNN:", missing)

    model_type = "cnn_rnn"

elif is_plain_resnet_ckpt:
    # Plain ResNet18 classifier checkpoint (frame-level model).
    # This script will run inference by sampling frames every 100 and averaging probabilities.
    weights = None  # weights not needed since we load from checkpoint
    model = models.resnet18(weights=weights)

    # Detect output dim from checkpoint
    out_dim = state_dict["fc.weight"].shape[0]
    model.fc = nn.Linear(model.fc.in_features, out_dim)
    model = model.to(DEVICE)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if len(unexpected) > 0:
        print("[WARN] Unexpected keys while loading ResNet:", unexpected)
    if len(missing) > 0:
        print("[WARN] Missing keys while loading ResNet:", missing)

    model_type = "resnet"
else:
    raise RuntimeError(
        "Unrecognized checkpoint format. Expected CNN+RNN (keys like 'encoder.*'/'rnn.*') "
        "or plain ResNet (keys include 'conv1.weight' and 'fc.weight')."
    )

model.eval()


# =========================
# INFERENCE + CSV
# =========================
results = []

with torch.no_grad():
    for video_name in tqdm(sorted(os.listdir(TEST_DIR))):
        if not video_name.lower().endswith(".mp4"):
            continue

        video_path = os.path.join(TEST_DIR, video_name)

        # Frames extracted here with sampling step=FRAME_STRIDE
        frames = sample_frames_every_n(video_path, stride=FRAME_STRIDE, max_frames=MAX_FRAMES_PER_VIDEO)


        frame_tensors = [transform(fr) for fr in frames]

        if model_type == "cnn_rnn":
            # Build tensor (1, T, C, H, W) + lengths (1,)
            seq = torch.stack(frame_tensors, dim=0)                 # (T, C, H, W)
            lengths = torch.tensor([seq.size(0)], dtype=torch.long) # (1,)

            seq = seq.unsqueeze(0).to(DEVICE)       # (1, T, C, H, W)
            lengths = lengths.to(DEVICE)

            # Model outputs a single logit per video
            logit = model(seq, lengths)             # (1,) or (1,1) depending on implementation
            logit = logit.view(-1)[0]
            prob = torch.sigmoid(logit).item()
            pred = 1 if prob >= 0.5 else 0

        else:
            # Plain ResNet: run per-frame and average probabilities (frames are sampled every 100 frames).
            imgs = torch.stack(frame_tensors, dim=0).to(DEVICE)     # (T, C, H, W)
            logits = model(imgs)                                    # (T, out_dim)

            if logits.ndim == 1:
                # (T,) -> binary logits
                probs = torch.sigmoid(logits)                       # (T,)
                prob = probs.mean().item()
            else:
                # (T, 2) -> softmax prob for class 1
                probs = torch.softmax(logits, dim=1)                # (T, 2)
                prob = probs[:, 1].mean().item()

            pred = 1 if prob >= 0.5 else 0

        vid_id = os.path.splitext(video_name)[0]
        results.append([vid_id, pred])


# =========================
# WRITE CSV
# =========================
with open(OUTPUT_CSV, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "label"])
    writer.writerows(results)

print(f"Fichier {OUTPUT_CSV} généré avec succès ✔")
