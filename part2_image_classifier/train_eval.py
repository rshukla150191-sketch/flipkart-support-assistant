"""
Part 2 -- Product Image Categoriser via Transfer Learning (Fashion-MNIST).

Requires internet access on first run to download:
  - Fashion-MNIST via torchvision (pinned source: zalandoresearch/fashion-mnist)
  - the pretrained ResNet-18 ImageNet weights

Run: python3 train_eval.py
Writes:
  ../models/product_classifier.pt
  data/sample_images/*.png   (>=5 real exported test images)
  confusion_matrix.csv, classification_report.txt
"""
import json
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, models, transforms

RANDOM_STATE = 42
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

IMG_SIZE = 224  # ResNet-18's expected input size
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
BATCH_SIZE = 256
LR = 1e-3
EPOCHS_HEAD = 8
FINE_TUNE_EPOCHS = 4
FINE_TUNE_LR = 1e-4
VAL_SIZE = 6000  # >= 5000 required, carved out of the 60k train split

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ---------------------------------------------------------------------------
# Task 1: load Fashion-MNIST, carve stratified validation split
# ---------------------------------------------------------------------------
raw_transform = transforms.ToTensor()
train_full = datasets.FashionMNIST(root="./fmnist_data", train=True, download=True,
                                    transform=raw_transform)
test_full = datasets.FashionMNIST(root="./fmnist_data", train=False, download=True,
                                   transform=raw_transform)

labels = np.array(train_full.targets)
rng = np.random.default_rng(RANDOM_STATE)
val_idx, train_idx = [], []
per_class_val = VAL_SIZE // 10
for c in range(10):
    idx_c = np.where(labels == c)[0]
    rng.shuffle(idx_c)
    val_idx.extend(idx_c[:per_class_val])
    train_idx.extend(idx_c[per_class_val:])
train_idx = np.array(train_idx)
val_idx = np.array(val_idx)

print(f"Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_full)}")

# ---------------------------------------------------------------------------
# Task 2: preprocessing for a pretrained backbone
# ---------------------------------------------------------------------------
preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

train_ds = datasets.FashionMNIST(root="./fmnist_data", train=True, download=False,
                                  transform=preprocess)
test_ds = datasets.FashionMNIST(root="./fmnist_data", train=False, download=False,
                                 transform=preprocess)
train_subset = Subset(train_ds, train_idx)
val_subset = Subset(train_ds, val_idx)

# ---------------------------------------------------------------------------
# Task 3: build transfer-learning model, cache frozen-backbone features
# ---------------------------------------------------------------------------
backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
feature_extractor = nn.Sequential(*list(backbone.children())[:-1])  # drop fc layer
for p in feature_extractor.parameters():
    p.requires_grad = False
feature_extractor.to(device).eval()


@torch.no_grad()
def cache_features(dataset, batch_size=256):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    feats, ys = [], []
    for xb, yb in loader:
        xb = xb.to(device)
        f = feature_extractor(xb).flatten(1)  # (B, 512)
        feats.append(f.cpu())
        ys.append(yb)
    return torch.cat(feats), torch.cat(ys)


print("Caching frozen-backbone features (one forward pass per split)...")
t0 = time.time()
train_feat, train_y = cache_features(train_subset)
val_feat, val_y = cache_features(val_subset)
test_feat, test_y = cache_features(test_ds)
print(f"Feature caching done in {time.time() - t0:.1f}s")

head = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 10))
head.to(device)
optimizer = torch.optim.Adam(head.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

train_loader = DataLoader(TensorDataset(train_feat, train_y), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TensorDataset(val_feat, val_y), batch_size=BATCH_SIZE)


def run_epoch(loader, train=True):
    head.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        if train:
            optimizer.zero_grad()
        out = head(xb)
        loss = criterion(out, yb)
        if train:
            loss.backward()
            optimizer.step()
        loss_sum += loss.item() * len(yb)
        correct += (out.argmax(1) == yb).sum().item()
        total += len(yb)
    return loss_sum / total, correct / total


print(f"\nTraining head only (feature extraction) | optimizer=Adam lr={LR} "
      f"batch_size={BATCH_SIZE} epochs={EPOCHS_HEAD}")
for epoch in range(EPOCHS_HEAD):
    tr_loss, tr_acc = run_epoch(train_loader, train=True)
    val_loss, val_acc = run_epoch(val_loader, train=False)
    print(f"  epoch {epoch+1}/{EPOCHS_HEAD} train_acc={tr_acc:.4f} val_acc={val_acc:.4f}")

feature_extraction_val_acc = val_acc
print(f"\nFeature-extraction validation accuracy: {feature_extraction_val_acc:.4f}")

# ---------------------------------------------------------------------------
# Task 4: fine-tune late layers if under 80% val accuracy
# ---------------------------------------------------------------------------
fine_tuned = False
if feature_extraction_val_acc < 0.80:
    print("\nFeature-extraction accuracy below 80% -- unfreezing late layer4 for fine-tuning.")
    fine_tuned = True
    for p in feature_extractor[7].parameters():  # layer4 of resnet18
        p.requires_grad = True

    full_model = nn.Sequential(feature_extractor, nn.Flatten(), head)
    ft_optimizer = torch.optim.Adam(
        [p for p in full_model.parameters() if p.requires_grad], lr=FINE_TUNE_LR)

    ft_train_loader = DataLoader(train_subset, batch_size=64, shuffle=True, num_workers=2)
    ft_val_loader = DataLoader(val_subset, batch_size=64, num_workers=2)

    def run_ft_epoch(loader, train=True):
        full_model.train(train)
        total, correct, loss_sum = 0, 0, 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if train:
                ft_optimizer.zero_grad()
            out = full_model(xb)
            loss = criterion(out, yb)
            if train:
                loss.backward()
                ft_optimizer.step()
            loss_sum += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(yb)
        return loss_sum / total, correct / total

    for epoch in range(FINE_TUNE_EPOCHS):
        tr_loss, tr_acc = run_ft_epoch(ft_train_loader, train=True)
        val_loss, val_acc = run_ft_epoch(ft_val_loader, train=False)
        print(f"  fine-tune epoch {epoch+1}/{FINE_TUNE_EPOCHS} "
              f"train_acc={tr_acc:.4f} val_acc={val_acc:.4f}")
    final_val_acc = val_acc
    eval_model = full_model
    eval_mode = "finetuned"
else:
    print("Feature-extraction accuracy already >= 80% -- fine-tuning skipped.")
    final_val_acc = feature_extraction_val_acc
    eval_model = None
    eval_mode = "feature_extraction"

print(f"\nBefore fine-tuning: {feature_extraction_val_acc:.4f} | "
      f"After: {final_val_acc:.4f} | fine_tuned={fine_tuned}")

# ---------------------------------------------------------------------------
# Task 5: final evaluation on held-out test split
# ---------------------------------------------------------------------------
print("\nEvaluating on held-out test split...")
if fine_tuned:
    full_model.eval()
    test_loader_raw = DataLoader(test_ds, batch_size=64, num_workers=2)
    all_preds, all_true = [], []
    with torch.no_grad():
        for xb, yb in test_loader_raw:
            xb = xb.to(device)
            out = full_model(xb)
            all_preds.append(out.argmax(1).cpu())
            all_true.append(yb)
    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_true).numpy()
else:
    head.eval()
    test_loader = DataLoader(TensorDataset(test_feat, test_y), batch_size=BATCH_SIZE)
    all_preds, all_true = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            out = head(xb.to(device))
            all_preds.append(out.argmax(1).cpu())
            all_true.append(yb)
    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_true).numpy()

test_acc = (y_pred == y_true).mean()
print(f"TEST ACCURACY: {test_acc:.4f}")

cm = confusion_matrix(y_true, y_pred)
report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
print("\nConfusion matrix:\n", cm)
print("\nPer-class precision/recall:\n", report)

np.savetxt("confusion_matrix.csv", cm, delimiter=",", fmt="%d",
           header=",".join(CLASS_NAMES), comments="")
with open("classification_report.txt", "w") as f:
    f.write(f"test_accuracy: {test_acc:.4f}\n")
    f.write(f"fine_tuned: {fine_tuned}\n")
    f.write(f"feature_extraction_val_acc: {feature_extraction_val_acc:.4f}\n")
    f.write(f"final_val_acc: {final_val_acc:.4f}\n\n")
    f.write(report)

# ---------------------------------------------------------------------------
# Task 6: name most-confused category pairs directly from the matrix
# ---------------------------------------------------------------------------
cm_offdiag = cm.copy()
np.fill_diagonal(cm_offdiag, 0)
top_confusions = np.dstack(np.unravel_index(
    np.argsort(-cm_offdiag, axis=None)[:5], cm_offdiag.shape))[0]
print("\nTop confused pairs (true -> predicted, count):")
for i, j in top_confusions:
    if cm_offdiag[i, j] > 0:
        print(f"  {CLASS_NAMES[i]} -> {CLASS_NAMES[j]}: {cm_offdiag[i, j]}")

# ---------------------------------------------------------------------------
# Task 7: save the model
# ---------------------------------------------------------------------------
save_obj = {
    "head_state_dict": head.state_dict(),
    "backbone_state_dict": feature_extractor.state_dict(),
    "fine_tuned": fine_tuned,
    "class_names": CLASS_NAMES,
    "img_size": IMG_SIZE,
    "imagenet_mean": IMAGENET_MEAN,
    "imagenet_std": IMAGENET_STD,
}
torch.save(save_obj, "../models/product_classifier.pt")
print("\nSaved: ../models/product_classifier.pt")

# ---------------------------------------------------------------------------
# Task 8: export real sample images as PNGs for Part 3's tool
# ---------------------------------------------------------------------------
import os
os.makedirs("data/sample_images", exist_ok=True)
raw_test = datasets.FashionMNIST(root="./fmnist_data", train=False, download=False)
chosen = {}
for i in range(len(raw_test)):
    _, label = raw_test[i]
    if label not in chosen:
        chosen[label] = i
    if len(chosen) >= 10:
        break

for label, idx in chosen.items():
    img, _ = raw_test[idx]  # PIL Image, 28x28 grayscale
    fname = f"data/sample_images/{idx:05d}_{CLASS_NAMES[label].replace('/', '-')}.png"
    img.save(fname)
    print("Saved sample image:", fname)

print("\nDone.")
