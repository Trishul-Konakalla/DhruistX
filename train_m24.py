"""M2.4 — Class-Conditional Augmentation + Soft Balanced Weights + Deeper Partial Unfreeze.

DESIGN RATIONALE (informed by M2.1–M2.3 audit):
  - M2.2A: WeightedRandomSampler hurt both Severe and PDR recall.
  - M2.2B: Focal Loss gamma=2 collapsed Severe recall to 41.67%.
  - M2.3:  Full backbone unfreeze improved Severe (+8.3pp) but hurt PDR (-5.4pp).
           Root cause: composite checkpoint metric allowed PDR to degrade because
           Severe gains outweighed PDR losses in the score.

THREE CONTROLLED CHANGES vs M2:

  1. CLASS-CONDITIONAL AUGMENTATION
     Severe (class 3) and PDR (class 4) receive stronger but clinically realistic
     augmentation: Rotation(20), ColorJitter(0.15,0.15), RandomResizedCrop(scale=0.80-1.0).
     No DR / Mild / Moderate keep M2-baseline augmentation: Rotation(10), ColorJitter(0.08).
     No HFlip on any class (retinal anatomical asymmetry).
     Rationale: gives minority classes more synthetic diversity without sampler bias.

  2. SOFT BALANCED WEIGHTS (sqrt-smoothed)
     M2 used raw inverse-frequency: [0.393, 2.071, 0.757, 3.873, 2.535].
     The extreme 3.87x weight on Severe may cause the optimizer to over-focus on
     Severe at PDR's expense. M2.4 uses sqrt(N/(5*count)) then re-normalizes to
     mean=1.0, producing softer weights that still up-weight minorities.

  3. DEEPER PARTIAL UNFREEZE (features[6:])
     M2 unfroze features[5:]. M2.3 unfroze all (too aggressive, hurt PDR).
     M2.4 unfreezes features[6:] — one step deeper than M2, more conservative
     than M2.3, targeting high-level semantic layers where DR features live.

  4. BALANCED CHECKPOINT METRIC
     0.35*MacroF1 + 0.325*SevereRecall + 0.325*PDRRecall
     Equal weight to both minority classes prevents one being sacrificed for the other.

UNCHANGED vs M2:
  - Same 2827/707 split, seed=42, no overlap
  - EfficientNet-B0 pretrained ImageNet
  - 224x224 input, ImageNet normalization
  - No WeightedRandomSampler, no Focal Loss, no HFlip
  - AdamW, CosineAnnealingLR, early stopping
  - Batch size 32

Saves to: M2_4_RESULTS/checkpoints/efficientnet_b0_m24_best.pth
NEVER touches: models/efficientnet_b0_best.pth
"""
import os, sys, time, random
import pandas as pd
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# ── PATHS ──────────────────────────────────────────────────────────────────────
BASE_DIR     = r"C:\Users\TRISHUL\Desktop\DhrustiX"
CLEANED_DIR  = os.path.join(BASE_DIR, "APTOS_CLEANED")
M2_RESULTS   = os.path.join(BASE_DIR, "M2_RESULTS")
OUT_DIR      = os.path.join(BASE_DIR, "M2_4_RESULTS")
CKPT_DIR     = os.path.join(OUT_DIR, "checkpoints")
LOGS_DIR     = os.path.join(OUT_DIR, "logs")
PLOTS_DIR    = os.path.join(OUT_DIR, "plots")
for d in [OUT_DIR, CKPT_DIR, LOGS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

BEST_M24_PATH = os.path.join(CKPT_DIR, "efficientnet_b0_m24_best.pth")
M2_CKPT_PATH  = os.path.join(BASE_DIR, "models", "efficientnet_b0_best.pth")
LOG_FILE      = os.path.join(LOGS_DIR, "train_log.txt")

with open(LOG_FILE, "w", encoding="utf-8") as f:
    f.write("M2.4 Training Log\n")

def log(msg=""):
    print(msg, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")

# ── REPRODUCIBILITY ────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log(f"Device: {device}")
if torch.cuda.is_available():
    log(f"GPU: {torch.cuda.get_device_name(0)}")
log(f"PyTorch: {torch.__version__}  Torchvision: {torchvision.__version__}  Python: {sys.version.split()[0]}")

# ── SAFETY: verify M2 checkpoint exists before doing anything ─────────────────
assert os.path.exists(M2_CKPT_PATH), f"M2 checkpoint missing: {M2_CKPT_PATH}"
m2_size = os.path.getsize(M2_CKPT_PATH)
log(f"M2 checkpoint verified: {M2_CKPT_PATH}  ({m2_size:,} bytes) -- WILL NOT BE TOUCHED")

CLASS_NAMES = {0: "No DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative DR"}
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
BATCH_SIZE = 32

# ── STEP 1: LOAD SAME M2 SPLIT ────────────────────────────────────────────────
log("\n== STEP 1: Loading M2 train/val split ==")
df_train = pd.read_csv(os.path.join(M2_RESULTS, "train_split.csv")).reset_index(drop=True)
df_val   = pd.read_csv(os.path.join(M2_RESULTS, "val_split.csv")).reset_index(drop=True)
assert len(df_train) == 2827 and len(df_val) == 707, "Split size mismatch"
assert len(set(df_train['id_code']) & set(df_val['id_code'])) == 0, "Data leakage detected"
log(f"Train: {len(df_train)}  Val: {len(df_val)}  -- no overlap confirmed")

# ── STEP 2: CLASS DISTRIBUTION ────────────────────────────────────────────────
log("\n== STEP 2: Class Distribution ==")
train_counts = df_train['diagnosis'].value_counts().sort_index().values
val_counts   = df_val['diagnosis'].value_counts().sort_index().values
N_train      = len(df_train)
log(f"{'Class':<20} {'Train N':>8} {'Train %':>8} {'Val N':>6}")
for c in range(5):
    log(f"  {CLASS_NAMES[c]:<18} {train_counts[c]:>8} {train_counts[c]/N_train*100:>7.1f}%  {val_counts[c]:>6}")

# ── STEP 3: CLASS-CONDITIONAL AUGMENTATION DATASET ───────────────────────────
log("\n== STEP 3: Class-Conditional Augmentation ==")
log("  Minority (Severe, PDR): Rotation(20), ColorJitter(0.15,0.15), RandomResizedCrop(scale=0.80-1.0)")
log("  Majority (No DR, Mild, Moderate): Rotation(10), ColorJitter(0.08,0.08)  [M2 baseline]")
log("  HFlip: DISABLED on all classes (retinal anatomical asymmetry)")

# Majority augmentation — identical to M2
_majority_aug = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.08, contrast=0.08),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

# Minority augmentation — stronger but clinically realistic
_minority_aug = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomResizedCrop(224, scale=(0.80, 1.0), ratio=(0.95, 1.05)),
    transforms.RandomRotation(degrees=20),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

# Validation: deterministic, no augmentation
_val_tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

MINORITY_CLASSES = {3, 4}  # Severe, Proliferative DR

class ConditionalDRDataset(Dataset):
    """Applies stronger augmentation to minority classes (Severe, PDR)."""
    def __init__(self, df, is_train=True):
        self.df       = df.reset_index(drop=True)
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        label = int(row['diagnosis'])
        img   = cv2.cvtColor(
            cv2.imread(os.path.join(CLEANED_DIR, row['image_path'])),
            cv2.COLOR_BGR2RGB
        )
        if self.is_train:
            tf = _minority_aug if label in MINORITY_CLASSES else _majority_aug
        else:
            tf = _val_tf
        return tf(img), label

train_dataset = ConditionalDRDataset(df_train, is_train=True)
val_dataset   = ConditionalDRDataset(df_val,   is_train=False)
train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader    = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
log(f"Datasets built. Train: {len(train_dataset)}  Val: {len(val_dataset)}")

# ── STEP 4: SOFT BALANCED WEIGHTS ────────────────────────────────────────────
log("\n== STEP 4: Soft Balanced Weights (sqrt-smoothed) ==")
# M2 raw inverse-frequency: N/(5*count)
raw_weights = N_train / (5.0 * train_counts.astype(np.float32))
# Sqrt-smoothing reduces extreme weights while preserving minority up-weighting
sqrt_weights = np.sqrt(raw_weights)
# Re-normalize so mean = 1.0 (keeps loss scale comparable to M2)
soft_weights = sqrt_weights / sqrt_weights.mean()
class_weights_tensor = torch.tensor(soft_weights, dtype=torch.float32).to(device)
log(f"  M2 raw weights  : {raw_weights.round(4).tolist()}")
log(f"  M2.4 soft weights: {soft_weights.round(4).tolist()}")
log(f"  Severe weight ratio M2.4/M2: {soft_weights[3]/raw_weights[3]:.3f}")
log(f"  PDR    weight ratio M2.4/M2: {soft_weights[4]/raw_weights[4]:.3f}")
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
log("Loss: CrossEntropyLoss(weight=soft_balanced)")

# ── STEP 5: MODEL ─────────────────────────────────────────────────────────────
log("\n== STEP 5: Building EfficientNet-B0 ==")
model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_features, 5))
model = model.to(device)
log(f"Classifier: Dropout(0.2) + Linear({in_features}, 5)")
log(f"M2 checkpoint untouched. M2.4 saves to: {BEST_M24_PATH}")

# ── COMPOSITE CHECKPOINT METRIC ───────────────────────────────────────────────
# Equal weight to both minority classes prevents one being sacrificed for the other.
# 0.35*MacroF1 + 0.325*SevereRecall + 0.325*PDRRecall
def composite(f1, sev, pdr):
    return 0.35 * f1 + 0.325 * sev + 0.325 * pdr

# ── EVAL HELPER ───────────────────────────────────────────────────────────────
def eval_epoch(mdl, loader):
    mdl.eval()
    running_loss, all_preds, all_targets = 0.0, [], []
    with torch.no_grad():
        for imgs, tgts in loader:
            imgs, tgts = imgs.to(device), tgts.to(device)
            out   = mdl(imgs)
            loss  = criterion(out, tgts)
            preds = torch.argmax(out, dim=1)
            running_loss += loss.item() * imgs.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(tgts.cpu().numpy())
    val_loss = running_loss / len(loader.dataset)
    val_acc  = accuracy_score(all_targets, all_preds)
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        all_targets, all_preds, average='macro', zero_division=0)
    _, r_cls, _, _ = precision_recall_fscore_support(
        all_targets, all_preds, average=None, labels=[0,1,2,3,4], zero_division=0)
    return val_loss, val_acc, p_mac, r_mac, f1_mac, np.array(all_preds), np.array(all_targets), r_cls

# ── TRAINING HISTORY ──────────────────────────────────────────────────────────
history = {
    'train_loss': [], 'train_acc': [],
    'val_loss':   [], 'val_acc':   [],
    'val_f1':     [], 'val_recall': [],
    'composite':  [], 'severe_recall': [], 'pdr_recall': []
}
best_composite = -1.0

# ── STAGE 1: Head warmup — backbone fully frozen (5 epochs, lr=1e-3) ──────────
log("\n== STAGE 1: Head Warmup (backbone frozen, 5 epochs, lr=1e-3) ==")
for p in model.features.parameters():
    p.requires_grad = False
for p in model.classifier.parameters():
    p.requires_grad = True

opt1    = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
STAGE1  = 5

for epoch in range(1, STAGE1 + 1):
    model.train()
    rl, correct, total, t0 = 0.0, 0, 0, time.time()
    for imgs, tgts in train_loader:
        imgs, tgts = imgs.to(device), tgts.to(device)
        opt1.zero_grad()
        out  = model(imgs)
        loss = criterion(out, tgts)
        loss.backward()
        opt1.step()
        rl      += loss.item() * imgs.size(0)
        correct += (torch.argmax(out, 1) == tgts).sum().item()
        total   += tgts.size(0)
    tl, ta = rl / total, correct / total
    vl, va, vp, vr, vf1, _, _, r_cls = eval_epoch(model, val_loader)
    comp = composite(vf1, r_cls[3], r_cls[4])
    history['train_loss'].append(tl); history['train_acc'].append(ta)
    history['val_loss'].append(vl);   history['val_acc'].append(va)
    history['val_f1'].append(vf1);    history['val_recall'].append(vr)
    history['composite'].append(comp)
    history['severe_recall'].append(r_cls[3]); history['pdr_recall'].append(r_cls[4])
    elapsed = time.time() - t0
    log(f"S1 Ep {epoch}/{STAGE1} ({elapsed:.1f}s) | TrLoss:{tl:.4f} TrAcc:{ta:.4f} | "
        f"ValLoss:{vl:.4f} ValAcc:{va:.4f} MacroF1:{vf1:.4f} Comp:{comp:.4f}")
    log(f"  NoDR:{r_cls[0]:.4f} Mild:{r_cls[1]:.4f} Mod:{r_cls[2]:.4f} "
        f"Sev:{r_cls[3]:.4f} PDR:{r_cls[4]:.4f}")
    if comp > best_composite:
        best_composite = comp
        torch.save(model.state_dict(), BEST_M24_PATH)
        log(f"  --> New best saved (Composite={best_composite:.4f})")

# ── STAGE 2: Deeper partial unfreeze — features[6:] + classifier ──────────────
# M2 unfroze features[5:]. M2.4 unfreezes features[6:] — one step deeper,
# more conservative than M2.3 (full unfreeze), targeting high-level semantic
# layers where DR-specific features (haemorrhages, exudates) are encoded.
log("\n== STAGE 2: Partial Unfreeze features[6:] + classifier (up to 20 epochs, lr=1e-4) ==")
for p in model.features[:6].parameters():
    p.requires_grad = False
for p in model.features[6:].parameters():
    p.requires_grad = True
for p in model.classifier.parameters():
    p.requires_grad = True

STAGE2   = 20
patience = 7
no_imp   = 0

opt2 = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-4, weight_decay=1e-4
)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=STAGE2, eta_min=1e-6)

for epoch in range(1, STAGE2 + 1):
    model.train()
    rl, correct, total, t0 = 0.0, 0, 0, time.time()
    for imgs, tgts in train_loader:
        imgs, tgts = imgs.to(device), tgts.to(device)
        opt2.zero_grad()
        out  = model(imgs)
        loss = criterion(out, tgts)
        loss.backward()
        opt2.step()
        rl      += loss.item() * imgs.size(0)
        correct += (torch.argmax(out, 1) == tgts).sum().item()
        total   += tgts.size(0)
    sched.step()
    tl, ta = rl / total, correct / total
    vl, va, vp, vr, vf1, _, _, r_cls = eval_epoch(model, val_loader)
    comp = composite(vf1, r_cls[3], r_cls[4])
    history['train_loss'].append(tl); history['train_acc'].append(ta)
    history['val_loss'].append(vl);   history['val_acc'].append(va)
    history['val_f1'].append(vf1);    history['val_recall'].append(vr)
    history['composite'].append(comp)
    history['severe_recall'].append(r_cls[3]); history['pdr_recall'].append(r_cls[4])
    elapsed = time.time() - t0
    log(f"S2 Ep {epoch}/{STAGE2} ({elapsed:.1f}s) | TrLoss:{tl:.4f} TrAcc:{ta:.4f} | "
        f"ValLoss:{vl:.4f} ValAcc:{va:.4f} MacroF1:{vf1:.4f} Comp:{comp:.4f}")
    log(f"  NoDR:{r_cls[0]:.4f} Mild:{r_cls[1]:.4f} Mod:{r_cls[2]:.4f} "
        f"Sev:{r_cls[3]:.4f} PDR:{r_cls[4]:.4f}")
    if comp > best_composite:
        best_composite = comp
        torch.save(model.state_dict(), BEST_M24_PATH)
        log(f"  --> New best saved (Composite={best_composite:.4f})")
        no_imp = 0
    else:
        no_imp += 1
        if no_imp >= patience:
            log(f"Early stopping at S2 epoch {epoch} (no composite gain for {patience} epochs)")
            break

# ── TRAINING CURVES ───────────────────────────────────────────────────────────
log("\n== Saving training curves ==")
ep = range(1, len(history['train_loss']) + 1)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(ep, history['train_loss'], 'b-o', ms=3, label='Train Loss')
axes[0].plot(ep, history['val_loss'],   'r-s', ms=3, label='Val Loss')
axes[0].axvline(x=STAGE1 + 0.5, color='gray', linestyle='--', label='Stage 2 Start')
axes[0].set_title('M2.4 Loss'); axes[0].set_xlabel('Epoch')
axes[0].legend(); axes[0].grid(True, alpha=0.4)

axes[1].plot(ep, history['train_acc'], 'b-o', ms=3, label='Train Acc')
axes[1].plot(ep, history['val_acc'],   'r-s', ms=3, label='Val Acc')
axes[1].plot(ep, history['val_f1'],    'g-^', ms=3, label='Val Macro F1')
axes[1].plot(ep, history['composite'], 'k-D', ms=3, label='Composite Score')
axes[1].axvline(x=STAGE1 + 0.5, color='gray', linestyle='--', label='Stage 2 Start')
axes[1].set_title('M2.4 Accuracy / F1 / Composite'); axes[1].set_xlabel('Epoch')
axes[1].legend(); axes[1].grid(True, alpha=0.4)

axes[2].plot(ep, history['val_recall'],    'm-o', ms=3, label='Macro Recall')
axes[2].plot(ep, history['severe_recall'], 'r-s', ms=3, label='Severe Recall')
axes[2].plot(ep, history['pdr_recall'],    'k-^', ms=3, label='PDR Recall')
axes[2].axvline(x=STAGE1 + 0.5, color='gray', linestyle='--', label='Stage 2 Start')
axes[2].set_title('M2.4 Per-class Recall'); axes[2].set_xlabel('Epoch')
axes[2].legend(); axes[2].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "training_curves.png"), dpi=300)
plt.close()
log(f"Training curves saved to {PLOTS_DIR}/training_curves.png")

# ── FINAL EVALUATION ON BEST CHECKPOINT ──────────────────────────────────────
log("\n== Final evaluation on best M2.4 checkpoint ==")
best_model = efficientnet_b0(weights=None)
best_model.classifier = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_features, 5))
best_model.load_state_dict(torch.load(BEST_M24_PATH, map_location=device, weights_only=True))
best_model = best_model.to(device)
best_model.eval()

all_preds, all_targets, all_probs = [], [], []
with torch.no_grad():
    for imgs, tgts in val_loader:
        imgs, tgts = imgs.to(device), tgts.to(device)
        out   = best_model(imgs)
        probs = torch.softmax(out, dim=1)
        all_preds.extend(torch.argmax(probs, 1).cpu().numpy())
        all_targets.extend(tgts.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

all_preds   = np.array(all_preds)
all_targets = np.array(all_targets)
all_probs   = np.array(all_probs)

val_acc = accuracy_score(all_targets, all_preds)
p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
    all_targets, all_preds, average='macro', zero_division=0)
p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
    all_targets, all_preds, average='weighted', zero_division=0)
p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
    all_targets, all_preds, average=None, labels=[0,1,2,3,4], zero_division=0)
cm = confusion_matrix(all_targets, all_preds, labels=[0,1,2,3,4])
comp_score = composite(f1_macro, r_cls[3], r_cls[4])

log(f"Accuracy      : {val_acc:.4f} ({val_acc*100:.2f}%)")
log(f"Macro F1      : {f1_macro:.4f}")
log(f"Macro Recall  : {r_macro:.4f}")
log(f"Severe Recall : {r_cls[3]:.4f}")
log(f"PDR Recall    : {r_cls[4]:.4f}")
log(f"Composite     : {comp_score:.4f}")

# ── CONFUSION MATRIX PLOT ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=[CLASS_NAMES[c] for c in range(5)],
            yticklabels=[CLASS_NAMES[c] for c in range(5)], ax=ax)
ax.set_title('M2.4 — Class-Conditional Aug + Soft Weights — Confusion Matrix',
             fontsize=11, fontweight='bold')
ax.set_xlabel('Predicted'); ax.set_ylabel('True')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=300)
plt.close()
log(f"Confusion matrix saved.")

# ── CLASSIFICATION REPORT ─────────────────────────────────────────────────────
report_lines = [
    "M2.4 CLASSIFICATION REPORT",
    "===========================",
    "Class-Conditional Augmentation + Soft Balanced Weights + Deeper Partial Unfreeze (features[6:])",
    "",
    f"Accuracy        : {val_acc:.4f} ({val_acc*100:.2f}%)",
    f"Macro Precision : {p_macro:.4f}",
    f"Macro Recall    : {r_macro:.4f}",
    f"Macro F1        : {f1_macro:.4f}",
    f"Weighted F1     : {f1_weighted:.4f}",
    f"Composite Score : {comp_score:.4f}  (0.35*F1 + 0.325*SevRec + 0.325*PDRRec)",
    "",
    f"{'Class':<20} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Sup':>5}",
    "-" * 48,
]
for c in range(5):
    report_lines.append(
        f"  {CLASS_NAMES[c]:<18} {p_cls[c]:>6.4f} {r_cls[c]:>6.4f} {f1_cls[c]:>6.4f} {sup_cls[c]:>5}")
report_lines += ["", "CONFUSION MATRIX", np.array2string(cm)]
report_text = "\n".join(report_lines)
with open(os.path.join(OUT_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
    f.write(report_text)
log("\n" + report_text)

# ── M2 vs M2.4 COMPARISON ────────────────────────────────────────────────────
M2_ACC  = 0.806223; M2_PREC = 0.667164; M2_REC  = 0.698542; M2_F1   = 0.671234
M2_NODR = 0.975000; M2_MILD = 0.735294; M2_MOD  = 0.625668
M2_SEV  = 0.638889; M2_PDR  = 0.517857
M2_COMP = composite(M2_F1, M2_SEV, M2_PDR)

comp_lines = [
    "M2 vs M2.4 COMPARISON",
    "======================",
    f"{'Metric':<25} {'M2':>8} {'M2.4':>8} {'Delta':>8}",
    "-" * 54,
    f"{'Accuracy':<25} {M2_ACC:>8.4f} {val_acc:>8.4f} {val_acc-M2_ACC:>+8.4f}",
    f"{'Macro Precision':<25} {M2_PREC:>8.4f} {p_macro:>8.4f} {p_macro-M2_PREC:>+8.4f}",
    f"{'Macro Recall':<25} {M2_REC:>8.4f} {r_macro:>8.4f} {r_macro-M2_REC:>+8.4f}",
    f"{'Macro F1':<25} {M2_F1:>8.4f} {f1_macro:>8.4f} {f1_macro-M2_F1:>+8.4f}",
    f"{'No DR Recall':<25} {M2_NODR:>8.4f} {r_cls[0]:>8.4f} {r_cls[0]-M2_NODR:>+8.4f}",
    f"{'Mild Recall':<25} {M2_MILD:>8.4f} {r_cls[1]:>8.4f} {r_cls[1]-M2_MILD:>+8.4f}",
    f"{'Moderate Recall':<25} {M2_MOD:>8.4f} {r_cls[2]:>8.4f} {r_cls[2]-M2_MOD:>+8.4f}",
    f"{'Severe Recall':<25} {M2_SEV:>8.4f} {r_cls[3]:>8.4f} {r_cls[3]-M2_SEV:>+8.4f}",
    f"{'Proliferative Recall':<25} {M2_PDR:>8.4f} {r_cls[4]:>8.4f} {r_cls[4]-M2_PDR:>+8.4f}",
    f"{'Composite Score':<25} {M2_COMP:>8.4f} {comp_score:>8.4f} {comp_score-M2_COMP:>+8.4f}",
]
comp_text = "\n".join(comp_lines)

sev_improved  = r_cls[3] > M2_SEV
pdr_improved  = r_cls[4] > M2_PDR
f1_improved   = f1_macro > M2_F1
comp_improved = comp_score > M2_COMP
nodr_ok       = r_cls[0] >= 0.90

if sev_improved and pdr_improved and f1_improved and nodr_ok:
    recommendation = "RECOMMEND REPLACING M2 — all primary targets improved"
elif comp_improved and nodr_ok and (sev_improved or pdr_improved):
    recommendation = "PARTIAL IMPROVEMENT — composite improved, review per-class tradeoffs"
elif comp_improved and not nodr_ok:
    recommendation = "MANUAL REVIEW NEEDED — composite improved but No DR recall degraded"
else:
    recommendation = "KEEP M2 — M2.4 did not improve sufficiently"

final_lines = [
    "",
    "=" * 58,
    "M2.4 EXPERIMENT COMPLETE",
    "=" * 58,
    "",
    "M2 BASELINE:",
    f"  Accuracy            : {M2_ACC*100:.2f}%",
    f"  Macro F1            : {M2_F1:.4f}",
    f"  Macro Recall        : {M2_REC:.4f}",
    f"  Severe Recall       : {M2_SEV:.4f}",
    f"  Proliferative Recall: {M2_PDR:.4f}",
    f"  Composite Score     : {M2_COMP:.4f}",
    "",
    "M2.4:",
    f"  Accuracy            : {val_acc*100:.2f}%",
    f"  Macro F1            : {f1_macro:.4f}",
    f"  Macro Recall        : {r_macro:.4f}",
    f"  Severe Recall       : {r_cls[3]:.4f}",
    f"  Proliferative Recall: {r_cls[4]:.4f}",
    f"  Composite Score     : {comp_score:.4f}",
    "",
    "CHANGE (M2.4 - M2):",
    f"  Accuracy            : {val_acc-M2_ACC:+.4f}",
    f"  Macro F1            : {f1_macro-M2_F1:+.4f}",
    f"  Macro Recall        : {r_macro-M2_REC:+.4f}",
    f"  Severe Recall       : {r_cls[3]-M2_SEV:+.4f}",
    f"  Proliferative Recall: {r_cls[4]-M2_PDR:+.4f}",
    f"  Composite Score     : {comp_score-M2_COMP:+.4f}",
    "",
    f"RECOMMENDATION: {recommendation}",
    "=" * 58,
]
final_text = "\n".join(final_lines)
full_comp_text = comp_text + "\n\n" + final_text
with open(os.path.join(OUT_DIR, "comparison_with_m2.txt"), "w", encoding="utf-8") as f:
    f.write(full_comp_text)
log("\n" + full_comp_text)

# ── TRAINING SUMMARY ──────────────────────────────────────────────────────────
summary_lines = [
    "M2.4 TRAINING SUMMARY",
    "======================",
    f"Architecture    : EfficientNet-B0 + Dropout(0.2) + Linear({in_features},5)",
    f"Checkpoint      : {BEST_M24_PATH}",
    f"M2 checkpoint   : {M2_CKPT_PATH} (UNTOUCHED)",
    f"Input resolution: 224x224 RGB",
    f"Normalization   : ImageNet mean/std",
    "",
    "DATASET",
    f"  Train: {len(df_train)} | Val: {len(df_val)} (same 80/20 split as M2, seed=42)",
    f"  Train class counts: {dict(zip(range(5), train_counts.tolist()))}",
    "",
    "TRAINING CONFIG",
    f"  Device     : {device}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""),
    f"  Seed       : {SEED}",
    f"  Batch size : {BATCH_SIZE}",
    f"  Sampler    : shuffle=True (no WeightedRandomSampler)",
    f"  Loss       : CrossEntropyLoss(weight=soft_balanced={soft_weights.round(4).tolist()})",
    f"  Stage 1    : {STAGE1} epochs, AdamW lr=1e-3 (head only, backbone frozen)",
    f"  Stage 2    : up to {STAGE2} epochs, features[6:]+classifier unfrozen,",
    f"               AdamW lr=1e-4, CosineAnnealingLR, patience={patience}",
    "  Augment    : Majority (No DR/Mild/Mod): Rotation(10)+ColorJitter(0.08) [M2 baseline]",
    "               Minority (Severe/PDR): RandomResizedCrop(0.80-1.0)+Rotation(20)+ColorJitter(0.15)",
    "               HFlip DISABLED on all classes",
    f"  Checkpoint : Composite = 0.35*MacroF1 + 0.325*SevereRecall + 0.325*PDRRecall",
    "",
    "CHANGES vs M2",
    "  1. Class-conditional augmentation: stronger aug for Severe/PDR only",
    "  2. Soft balanced weights: sqrt-smoothed inverse-frequency, mean-normalized",
    "  3. Deeper partial unfreeze: features[6:] (M2 used features[5:])",
    "  4. Balanced composite checkpoint metric: equal weight to Severe and PDR recall",
    "",
    f"Python     : {sys.version.split()[0]}",
    f"PyTorch    : {torch.__version__}",
    f"Torchvision: {torchvision.__version__}",
    f"CUDA       : {torch.cuda.is_available()}",
]
summary_text = "\n".join(summary_lines)
with open(os.path.join(OUT_DIR, "training_summary.txt"), "w", encoding="utf-8") as f:
    f.write(summary_text)
log("\n" + summary_text)

# ── FINAL SAFETY CHECK ────────────────────────────────────────────────────────
assert os.path.exists(M2_CKPT_PATH), "ERROR: M2 checkpoint missing after training!"
m2_size_after = os.path.getsize(M2_CKPT_PATH)
assert m2_size_after == m2_size, (
    f"ERROR: M2 checkpoint size changed! Before={m2_size} After={m2_size_after}")
log(f"\nM2 checkpoint safety check PASSED: size={m2_size_after:,} bytes (unchanged)")
log("M2.4 training complete.")
