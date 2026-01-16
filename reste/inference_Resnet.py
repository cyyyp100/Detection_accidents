import os
import cv2
import torch
import csv
from torchvision import models, transforms
from torch import nn
from tqdm import tqdm

# =========================
# CONFIG
# =========================
TEST_DIR = "data/test-data"
MODEL_PATH = "accident_classifier.pth"
OUTPUT_CSV = "submission.csv"
IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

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
        raise ValueError(f"Erreur lecture vidéo {video_path}")

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame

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
# LOAD MODEL
# =========================
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

# =========================
# INFERENCE + CSV
# =========================
results = []

with torch.no_grad():
    for video_name in tqdm(sorted(os.listdir(TEST_DIR))):
        if not video_name.endswith(".mp4"):
            continue

        video_path = os.path.join(TEST_DIR, video_name)
        frame = get_middle_frame(video_path)
        frame = transform(frame).unsqueeze(0).to(DEVICE)

        output = model(frame)
        pred = torch.argmax(output, dim=1).item()

        vid_id = os.path.splitext(video_name)[0]
        results.append([vid_id, pred])

# =========================
# WRITE CSV
# =========================
with open(OUTPUT_CSV, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["vid_id", "label"])
    writer.writerows(results)

print(f"Fichier {OUTPUT_CSV} généré avec succès ✔")
