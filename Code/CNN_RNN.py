import os
import platform
import cv2
import random
from typing import List, Optional, Tuple, Dict

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import models, transforms
from torch.nn.utils.rnn import pack_padded_sequence
import torch.nn.functional as F
from collections import Counter


# ============================================================
# CONFIG
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, "data", "train-data")
TEST_DIR = os.path.join(BASE_DIR, "data", "test-data")

BATCH_SIZE = 8
EPOCHS = 50
LR = 1e-4
IMG_SIZE = 224

FRAME_STRIDE = 10
MAX_FRAMES_PER_VIDEO = 100

PATIENCE = 4

# Device
if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

print(f"Using device: {DEVICE}")

NUM_WORKERS = 0 if platform.system() == "Darwin" else 4


# ============================================================
# 1) Frame sampling avec gestion d'erreurs améliorée
# ============================================================
def sample_frames_every_n(
    video_path: str,
    stride: int = FRAME_STRIDE,
    max_frames: Optional[int] = None,
) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Impossible d'ouvrir la vidéo: {video_path}")

    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Ajustement du stride si la vidéo est trop courte
    if length > 0 and length < stride:
        stride = max(1, length // 5)

    frames: List[np.ndarray] = []
    skip_ratio = 0.2  
    start_frame = int(length * skip_ratio)

    frame_idx = 0
    global_idx = 0


    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        if global_idx < start_frame:
            global_idx += 1
            continue
        if frame_bgr is None or frame_bgr.size == 0:
            frame_idx += 1
            continue

        if frame_idx % stride == 0:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            if max_frames is not None and len(frames) >= max_frames:
                break

        frame_idx += 1
        global_idx += 1

    cap.release()

    if len(frames) == 0:
        raise ValueError(f"Aucune frame valide extraite: {video_path}")

    return frames


# ============================================================
# 2) Transforms avec data augmentation
# ============================================================
TRAIN_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

VAL_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ========================== ==================================
# 3) Split stratifié
# ============================================================
def stratified_split(dataset, val_frac: float = 0.15, seed: int = 42):
    labels = []
    # dataset.samples contient des tuples (video_path, label_int)
    for i in range(len(dataset)):
        _, label = dataset.samples[i]
        labels.append(label)
    
    labels = np.array(labels)
    
    # Compter les classes
    unique, counts = np.unique(labels, return_counts=True)
    print(f"\n📊 Distribution des classes dans le dataset complet:")
    for cls, count in zip(unique, counts):
        cls_name = "neg" if cls == 0 else "pos"
        print(f"   {cls_name}: {count} vidéos ({count/len(labels)*100:.1f}%)")
    
    # Split stratifié
    np.random.seed(seed)
    train_indices = []
    val_indices = []
    
    for cls in unique:
        cls_indices = np.where(labels == cls)[0]
        np.random.shuffle(cls_indices)
        
        n_val = max(1, int(len(cls_indices) * val_frac))
        val_indices.extend(cls_indices[:n_val])
        train_indices.extend(cls_indices[n_val:])
    
    # Vérifier la distribution
    train_labels = labels[train_indices]
    val_labels = labels[val_indices]
    
    print(f"\n📊 Distribution après split stratifié:")
    print(f"   Train - Total: {len(train_indices)}")
    for cls in unique:
        count = np.sum(train_labels == cls)
        cls_name = "neg" if cls == 0 else "pos"
        print(f"      {cls_name}: {count} ({count/len(train_labels)*100:.1f}%)")
    
    print(f"   Val - Total: {len(val_indices)}")
    for cls in unique:
        count = np.sum(val_labels == cls)
        cls_name = "neg" if cls == 0 else "pos"
        print(f"      {cls_name}: {count} ({count/len(val_labels)*100:.1f}%)")
    
    # Calculer les poids de classe pour loss balancée
    class_counts = Counter(train_labels)
    total = len(train_labels)
    class_weights = {cls: total / (len(class_counts) * count) 
                    for cls, count in class_counts.items()}
    
    weights_tensor = torch.tensor([class_weights[0], class_weights[1]], 
                                  dtype=torch.float32)
    
    print(f"\n⚖️  Poids des classes pour loss balancée:")
    print(f"   neg: {class_weights[0]:.3f}")
    print(f"   pos: {class_weights[1]:.3f}")
    
    return train_indices, val_indices, weights_tensor


# ============================================================
# 4) Datasets avec gestion d'erreurs
# ============================================================
class LabeledVideoSequenceDataset(Dataset):

    def __init__(
        self,
        root_dir: str,
        transform=None,
        stride: int = 10,
        max_frames: Optional[int] = None,
    ):
        self.samples: List[Tuple[str, int]] = []
        self.transform = transform
        self.stride = stride
        self.max_frames = max_frames
        self.failed_videos = []

        for label, cls in enumerate(["neg", "pos"]):
            cls_dir = os.path.join(root_dir, cls)
            if not os.path.exists(cls_dir):
                print(f"⚠️  Dossier manquant: {cls_dir}")
                continue

            videos = [v for v in os.listdir(cls_dir) if v.lower().endswith(".mp4")]
            print(f"Trouvé {len(videos)} vidéos dans {cls}/")
            
            for vid in videos:
                self.samples.append((os.path.join(cls_dir, vid), label))

        random.shuffle(self.samples)
        print(f"Total: {len(self.samples)} vidéos chargées")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        video_path, label_int = self.samples[idx]
        
        try:
            frames = sample_frames_every_n(
                video_path,
                stride=self.stride,
                max_frames=self.max_frames,
            )

            tensors = []
            for fr in frames:
                if self.transform is not None:
                    tensors.append(self.transform(fr))
                else:
                    t = torch.from_numpy(fr).permute(2, 0, 1).float() / 255.0
                    tensors.append(t)

            seq = torch.stack(tensors, dim=0)
            length = seq.size(0)
            label = torch.tensor(float(label_int), dtype=torch.float32)
            
            return seq, length, label
            
        except Exception as e:
            if video_path not in self.failed_videos:
                print(f"⚠️  Erreur avec {video_path}: {e}")
                self.failed_videos.append(video_path)
            
            # Retourner une vidéo aléatoire valide
            new_idx = random.randint(0, len(self.samples) - 1)
            if new_idx != idx:
                return self.__getitem__(new_idx)
            else:
                raise RuntimeError(f"Impossible de charger la vidéo: {video_path}")


class UnlabeledVideoSequenceDataset(Dataset):

    def __init__(
        self,
        root_dir: str,
        transform=None,
        stride: int = 10,
        max_frames: Optional[int] = None,
    ):
        self.root_dir = root_dir
        self.transform = transform
        self.stride = stride
        self.max_frames = max_frames

        if not os.path.exists(root_dir):
            self.video_paths = []
        else:
            self.video_paths = [
                os.path.join(root_dir, f)
                for f in sorted(os.listdir(root_dir))
                if f.lower().endswith(".mp4")
            ]

    def __len__(self) -> int:
        return len(self.video_paths)

    def __getitem__(self, idx: int):
        video_path = self.video_paths[idx]
        
        try:
            frames = sample_frames_every_n(
                video_path,
                stride=self.stride,
                max_frames=self.max_frames,
            )

            tensors = []
            for fr in frames:
                if self.transform is not None:
                    tensors.append(self.transform(fr))
                else:
                    t = torch.from_numpy(fr).permute(2, 0, 1).float() / 255.0
                    tensors.append(t)

            seq = torch.stack(tensors, dim=0)
            length = seq.size(0)
            
            return seq, length, video_path
            
        except Exception as e:
            print(f"⚠️  Erreur avec {video_path}: {e}")
            # Retourner une séquence factice
            dummy_seq = torch.zeros((1, 3, IMG_SIZE, IMG_SIZE))
            return dummy_seq, 1, video_path


def pad_collate_fn(batch):

    seqs, lengths, third = zip(*batch)
    lengths_t = torch.tensor(lengths, dtype=torch.long)

    B = len(seqs)
    T_max = int(max(lengths))
    C, H, W = seqs[0].shape[1:]

    padded = torch.zeros((B, T_max, C, H, W), dtype=seqs[0].dtype)
    for i, s in enumerate(seqs):
        padded[i, : s.size(0)] = s

    if isinstance(third[0], torch.Tensor):
        labels = torch.stack(third).float()
        return padded, lengths_t, labels
    else:
        paths = list(third)
        return padded, lengths_t, paths


# ============================================================
# 5) CNN Encoder optimisé
# ============================================================
class CNNEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        backbone = models.convnext_tiny(weights=weights)

        self.feature_dim = backbone.classifier[2].in_features  # 768
        self.backbone = backbone.features
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.backbone(x)
        x = self.gap(x)
        return x.flatten(1)

# ============================================================
# 6) Modèle CNN-LSTM amélioré
# ============================================================
class VideoLSTMClassifier(nn.Module):

    def __init__(
        self,
        encoder: CNNEncoder,
        hidden_size = 512,
        num_layers: int = 2,
        dropout: float = 0.3,
        use_attention: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.use_attention = use_attention

        self.lstm = nn.LSTM(
            input_size=encoder.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        lstm_output_size = hidden_size * 2  # bidirectionnel
        
        if use_attention:
            self.attention = nn.Linear(lstm_output_size, 1)
        
        self.fc = nn.Sequential(
            nn.Linear(lstm_output_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )

    def forward(self, frames: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = frames.shape

        # Encoder CNN
        flat = frames.view(B * T, C, H, W)
        feat_flat = self.encoder(flat)
        feats = feat_flat.view(B, T, -1)

        # LSTM avec packing
        lengths_cpu = lengths.detach().cpu()
        packed = pack_padded_sequence(
            feats, lengths_cpu, batch_first=True, enforce_sorted=False
        )

        lstm_out, (h_n, _) = self.lstm(packed)
        
        # Unpack
        lstm_out, _ = torch.nn.utils.rnn.pad_packed_sequence(
            lstm_out, batch_first=True
        )

        if self.use_attention:
            # Attention pooling
            attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
            video_repr = torch.sum(attn_weights * lstm_out, dim=1)
        else:
            # Mean pooling sur la séquence
            mask = torch.arange(T, device=frames.device)[None, :] < lengths[:, None]
            mask = mask.unsqueeze(-1).float()
            video_repr = (lstm_out * mask).sum(dim=1) / lengths.unsqueeze(-1).float()

        logits = self.fc(video_repr).squeeze(1)
        return logits


# ============================================================
# 7) Training avec early stopping et LR scheduler
# ============================================================
class EarlyStopping:
    
    def __init__(self, patience: int = 7, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_model_state = None
        
    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_model_state = model.state_dict().copy()
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        else:
            self.best_loss = val_loss
            self.best_model_state = model.state_dict().copy()
            self.counter = 0
        return False


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer,
    criterion,
    device: str,
) -> Tuple[float, float]:
    """Entraînement sur une époque"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for step, (frames, lengths, labels) in enumerate(loader):
        if step == 0:
            print("\n⏳ Première batch en cours... (extraction frames + transforms)")
        elif step % 50 == 0:
            print(f"   ...progress: batch {step}/{len(loader)}")
        frames = frames.to(device)
        lengths = lengths.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        
        logits = model(frames, lengths)
        loss = criterion(logits, labels)
        
        loss.backward()
        
        # Gradient clipping pour stabilité
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()

        total_loss += loss.item()
        
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.numel()

    avg_loss = total_loss / len(loader)
    acc = correct / total
    return avg_loss, acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion,
    device: str,
) -> Tuple[float, float, Dict[str, float]]:
    """Évaluation avec métriques détaillées"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    all_preds = []
    all_labels = []

    for frames, lengths, labels in loader:
        frames = frames.to(device)
        lengths = lengths.to(device)
        labels = labels.to(device)

        logits = model(frames, lengths)
        loss = criterion(logits, labels)
        total_loss += loss.item()

        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()

        correct += (preds == labels).sum().item()
        total += labels.numel()
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    acc = correct / total
    
    # Calcul de métriques supplémentaires
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    tp = ((all_preds == 1) & (all_labels == 1)).sum()
    fp = ((all_preds == 1) & (all_labels == 0)).sum()
    fn = ((all_preds == 0) & (all_labels == 1)).sum()
    tn = ((all_preds == 0) & (all_labels == 0)).sum()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    metrics = {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'tn': int(tn),
    }
    
    return avg_loss, acc, metrics


@torch.no_grad()
def inference_and_export_csv(
    model: nn.Module,
    loader: DataLoader,
    out_csv: str,
    device: str,
) -> None:
    """Inférence et export CSV"""
    model.eval()
    rows = []
    
    for frames, lengths, paths in loader:
        frames = frames.to(device)
        lengths = lengths.to(device)

        logits = model(frames, lengths)
        probs = torch.sigmoid(logits).cpu().numpy()

        for path, prob in zip(paths, probs):
            pred = 1 if prob >= 0.5 else 0
            rows.append({
                'video_path': os.path.basename(path),
                'prediction': 'pos' if pred == 1 else 'neg',
                'prob_pos': float(prob),
                'prob_neg': float(1 - prob),
            })

    with open(out_csv, 'w', encoding='utf-8') as f:
        f.write('video_path,prediction,prob_pos,prob_neg\n')
        for row in rows:
            f.write(f"{row['video_path']},{row['prediction']},"
                   f"{row['prob_pos']:.6f},{row['prob_neg']:.6f}\n")

    print(f"\n✅ Prédictions exportées: {out_csv}")


# ============================================================
# 8) Main
# ============================================================
def main() -> None:
    print("="*60)
    print("🎬 CNN-LSTM Video Classifier (Version Optimisée)")
    print("="*60)
    
    # Dataset complet
    full_dataset = LabeledVideoSequenceDataset(
        TRAIN_DIR,
        transform=None,  # On appliquera les transforms après split
        stride=FRAME_STRIDE,
        max_frames=60,
    )
    
    if len(full_dataset) == 0:
        raise RuntimeError(
            f"❌ Aucune vidéo d'entraînement trouvée dans {TRAIN_DIR}"
        )

    # Split stratifié
    train_indices, val_indices, class_weights = stratified_split(
        full_dataset, val_frac=0.15, seed=42
    )
    
    # Créer les subsets
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    
    # Appliquer les transforms appropriés
    full_dataset.transform = TRAIN_TRANSFORM  # Pour le train
    
    # Pour la validation, on doit créer un nouveau dataset
    val_full_dataset = LabeledVideoSequenceDataset(
        TRAIN_DIR,
        transform=VAL_TRANSFORM,
        stride=FRAME_STRIDE,
        max_frames=60,
    )
    val_dataset = Subset(val_full_dataset, val_indices)

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=pad_collate_fn,
        pin_memory=True if DEVICE == "cuda" else False,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=pad_collate_fn,
        pin_memory=True if DEVICE == "cuda" else False,
    )

    # Modèle
    print("\n📦 Construction du modèle...")
    encoder = CNNEncoder(pretrained=True)
    model = VideoLSTMClassifier(
        encoder=encoder,
        hidden_size=512,
        num_layers=2,
        dropout=0.3,
        use_attention=True,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")

    # Optimizer et scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    # Loss avec pondération des classes
    pos_weight = class_weights[1] / class_weights[0]
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(DEVICE))
    print(f"   Utilisation de BCEWithLogitsLoss avec pos_weight={pos_weight:.3f}")
    
    # Early stopping
    early_stopping = EarlyStopping(patience=PATIENCE)

    # Training
    print(f"\n🚀 Début de l'entraînement ({EPOCHS} époques max)")
    print("-" * 60)
    
    best_val_acc = 0.0
    best_val_f1 = 0.0
    best_epoch = 0

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, DEVICE
        )
        val_loss, val_acc, val_metrics = evaluate(
            model, val_loader, criterion, DEVICE
        )
        
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1:2d}/{EPOCHS} | "
              f"Train: loss={train_loss:.4f} acc={train_acc:.4f} | "
              f"Val: loss={val_loss:.4f} acc={val_acc:.4f} "
              f"F1={val_metrics['f1']:.4f} P={val_metrics['precision']:.3f} R={val_metrics['recall']:.3f}")
        
        # Sauvegarder le meilleur modèle basé sur F1-score
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            best_val_acc = val_acc
            best_epoch = epoch + 1
            torch.save(
                {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_f1': val_metrics['f1'],
                    'val_metrics': val_metrics,
                },
                os.path.join(BASE_DIR, "best_model.pth")
            )
        
        # Early stopping
        if early_stopping(val_loss, model):
            print(f"\n⚠️  Early stopping à l'époque {epoch+1}")
            model.load_state_dict(early_stopping.best_model_state)
            break

    print(f"\n✅ Meilleur résultat validation:")
    print(f"   Accuracy: {best_val_acc:.4f}")
    print(f"   F1-Score: {best_val_f1:.4f}")
    print(f"   Époque: {best_epoch}")

    # Charger le meilleur modèle pour l'inférence
    checkpoint = torch.load(
        os.path.join(BASE_DIR, "best_model.pth"),
        weights_only=False
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"\n📊 Matrice de confusion (meilleur modèle):")
    print(f"   TP={checkpoint['val_metrics']['tp']} FP={checkpoint['val_metrics']['fp']}")
    print(f"   FN={checkpoint['val_metrics']['fn']} TN={checkpoint['val_metrics']['tn']}")

    # Inference sur test
    test_dataset = UnlabeledVideoSequenceDataset(
        TEST_DIR,
        transform=VAL_TRANSFORM,
        stride=FRAME_STRIDE,
        max_frames=60,
    )
    
    if len(test_dataset) > 0:
        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            collate_fn=pad_collate_fn,
        )
        
        out_csv = os.path.join(BASE_DIR, "test_predictions.csv")
        inference_and_export_csv(model, test_loader, out_csv, DEVICE)
    else:
        print(f"\nℹ️  Aucune vidéo de test dans {TEST_DIR}")

    print("\n✅ Entraînement terminé!")


if __name__ == "__main__":
    torch.multiprocessing.freeze_support()
    main()