"""M2.2 Experiment B — Focal Loss (gamma=2, M2 baseline alpha weights).

Single controlled change vs M2:
  - Loss: FocalLoss(gamma=2, alpha=M2_class_weights) instead of CrossEntropyLoss
  - Sampler: shuffle=True (same as M2, no WeightedRandomSampler)
  - Augmentation: same as M2 (Rotation10, ColorJitter0.08, no HFlip)
  - Architecture, split, seed, optimizer, scheduler: identical to M2

Saves to: M2_2_RESULTS/checkpoints/efficientnet_b0_m22b_best.pth
Never touches: models/efficientnet_b0_best.pth
"""
import os, sys, time, random
import pandas as pd
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# ── PATHS ──────────────────────────────────────────────────────────────────────
BASE_DIR    = r"C:\Users\TRISHUL\Desktop\DhrustiX"
CLEANED_DIR = os.path.join(BASE_DIR, "APTOS_CLEANED")
M2_RESULTS  = os.path.join(BASE_DIR, "M2_RESULTS")
OUT_DIR     = os.path.join(BASE_DIR, "M2_2_RESULTS")
CKPT_DIR    = os.path.join(OUT_DIR, "checkpoints")
LOGS_DIR    = os.path.join(OUT_DIR, "logs")
PLOTS_DIR   = os.path.join(OUT_DIR, "plots")
for d in [OUT_DIR, CKPT_DIR, LOGS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

BEST_M22B_PATH = os.path.join(CKPT_DIR, "efficientnet_b0_m22b_best.pth")
M2_CKPT_PATH   = os.path.join(BASE_DIR, "models", "efficientnet_b0_best.pth")
LOG_FILE       = os.path.join(LOGS_DIR, "train_log_b.txt")

with open(LOG_FILE, "w", encoding="utf-8") as f:
    f.write("M2.2 Experiment B Training Log\n")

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

# ── STEP 1: LOAD SAME M2 TRAIN/VAL SPLIT ──────────────────────────────────────
log("\n== STEP 1: Loading M2 train/val split ==")
df_train = pd.read_csv(os.path.join(M2_RESULTS, "train_split.csv")).reset_index(drop=True)
df_val   = pd.read_csv(os.path.join(M2_RESULTS, "val_split.csv")).reset_index(drop=True)
assert len(df_train) == 2827 and len(df_val) == 707, "Split size mismatch"
assert len(set(df_train['id_code']) & set(df_val['id_code'])) == 0, "Data leakage detected"
log(f"Train: {len(df_train)}  Val: {len(df_val)}  -- no overlap confirmed")

# ── STEP 2: CLASS DISTRIBUTION ────────────────────────────────────────────────
log("\n== STEP 2: Class Distribution ==")
CLASS_NAMES  = {0:'No DR', 1:'Mild', 2:'Moderate', 3:'Severe', 4:'Proliferative DR'}
train_counts = df_train['diagnosis'].value_counts().sort_index().values
val_counts   = df_val['diagnosis'].value_counts().sort_index().values
N_train      = len(df_train)
log(f"{'Class':<20} {'Train N':>8} {'Train %':>8} {'Val N':>6}")
for c in range(5):
    log(f"  {CLASS_NAMES[c]:<18} {train_counts[c]:>8} {train_counts[c]/N_train*100:>7.1f}%  {val_counts[c]:>6}")

# ── STEP 3: PRELOAD TENSORS ────────────────────────────────────────────────────
log("\nPre-loading tensors into RAM...")

def load_tensor(row_tuple):
    _, row = row_tuple
    img = cv2.cvtColor(cv2.imread(os.path.join(CLEANED_DIR, row['image_path'])), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img).permute(2, 0, 1).float() / 255.0, int(row['diagnosis'])

with ThreadPoolExecutor(max_workers=16) as ex:
    train_tensors = list(ex.map(load_tensor, df_train.iterrows()))
    val_tensors   = list(ex.map(load_tensor, df_val.iterrows()))

log("Tensors loaded.")

# ── DATASET ────────────────────────────────────────────────────────────────────
class TensorDRDataset(Dataset):
    def __init__(self, data, transform=None):
        self.data = data
        self.transform = transform
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        t, label = self.data[idx]
        if self.transform:
            t = self.transform(t)
        return t, label

# IDENTICAL to M2 augmentation — no change here, isolating loss function only.
train_tf = transforms.Compose([
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.08, contrast=0.08),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
val_tf = transforms.Compose([
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_dataset = TensorDRDataset(train_tensors, transform=train_tf)
val_dataset   = TensorDRDataset(val_tensors,   transform=val_tf)

# IDENTICAL to M2 sampler — shuffle=True, no WeightedRandomSampler.
BATCH_SIZE   = 32
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
log(f"Sampler: shuffle=True (same as M2)  Batch size: {BATCH_SIZE}")

# ── STEP 4: FOCAL LOSS ────────────────────────────────────────────────────────
# Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
# gamma=2 is the standard value from Lin et al. (2017).
# alpha = M2 inverse-frequency class weights (same values M2 used in CE loss).
# The (1-p_t)^gamma modulating factor down-weights easy examples and focuses
# training on hard, misclassified examples — directly addressing the problem
# that the model is too confident on majority-class easy examples.
# No sampler is used so this is a clean single-variable comparison.
log("\n== STEP 4: Focal Loss (gamma=2, alpha=M2 class weights) ==")

base_weights = (N_train / (5.0 * train_counts)).astype(np.float32)
log(f"Alpha weights (M2 baseline): {base_weights.round(4).tolist()}")

class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha    = alpha          # per-class weight tensor on device
        self.gamma    = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        # Standard CE per sample (no reduction)
        ce = F.cross_entropy(logits, targets, weight=self.alpha, reduction='none')
        # p_t = exp(-ce) since CE = -log(p_t) when alpha=1; with alpha we
        # compute p_t from softmax directly for the modulating factor.
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction='none'))
        focal_weight = (1.0 - pt) ** self.gamma
        loss = focal_weight * ce
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

alpha_tensor = torch.tensor(base_weights, dtype=torch.float32).to(device)
criterion    = FocalLoss(alpha=alpha_tensor, gamma=2.0)
log(f"Loss: FocalLoss(gamma=2.0, alpha={base_weights.round(4).tolist()})")

# ── STEP 5: BUILD MODEL ───────────────────────────────────────────────────────
log("\n== STEP 5: Building EfficientNet-B0 ==")
model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_features, 5))
model = model.to(device)
log(f"Classifier: Dropout(0.2) + Linear({in_features}, 5)")
log(f"M2 checkpoint will NOT be touched. Exp B saves to: {BEST_M22B_PATH}")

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

# ── STEP 6: TWO-STAGE TRAINING (identical schedule to M2) ─────────────────────
history = {
    'train_loss':[], 'train_acc':[], 'val_loss':[], 'val_acc':[],
    'val_f1':[], 'val_recall':[], 'severe_recall':[], 'pdr_recall':[]
}
best_f1 = -1.0

# STAGE 1: Freeze backbone, warm up head — 5 epochs, lr=1e-3 (same as M2)
log("\n== STAGE 1: Head Warmup (backbone frozen, 5 epochs) ==")
for p in model.features.parameters(): p.requires_grad = False
for p in model.classifier.parameters(): p.requires_grad = True
opt1 = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)

STAGE1 = 5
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
    history['train_loss'].append(tl); history['train_acc'].append(ta)
    history['val_loss'].append(vl);   history['val_acc'].append(va)
    history['val_f1'].append(vf1);    history['val_recall'].append(vr)
    history['severe_recall'].append(r_cls[3]); history['pdr_recall'].append(r_cls[4])
    elapsed = time.time() - t0
    log(f"S1 Ep {epoch}/{STAGE1} ({elapsed:.1f}s) | TrLoss:{tl:.4f} TrAcc:{ta:.4f} | "
        f"ValLoss:{vl:.4f} ValAcc:{va:.4f} MacroPrec:{vp:.4f} MacroRec:{vr:.4f} MacroF1:{vf1:.4f}")
    log(f"  NoDR:{r_cls[0]:.4f} Mild:{r_cls[1]:.4f} Mod:{r_cls[2]:.4f} "
        f"Sev:{r_cls[3]:.4f} PDR:{r_cls[4]:.4f}")
    if vf1 > best_f1:
        best_f1 = vf1
        torch.save(model.state_dict(), BEST_M22B_PATH)
        log(f"  --> New best saved (MacroF1={best_f1:.4f})")

# STAGE 2: Unfreeze upper backbone — 15 epochs, lr=1e-4, CosineAnnealingLR
# patience=6 (same as M2)
log("\n== STAGE 2: Fine-Tuning Upper Backbone (up to 15 epochs) ==")
for p in model.features[5:].parameters(): p.requires_grad = True
STAGE2   = 15
opt2     = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-4)
sched    = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=STAGE2, eta_min=1e-6)
patience, no_imp = 6, 0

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
    history['train_loss'].append(tl); history['train_acc'].append(ta)
    history['val_loss'].append(vl);   history['val_acc'].append(va)
    history['val_f1'].append(vf1);    history['val_recall'].append(vr)
    history['severe_recall'].append(r_cls[3]); history['pdr_recall'].append(r_cls[4])
    elapsed = time.time() - t0
    log(f"S2 Ep {epoch}/{STAGE2} ({elapsed:.1f}s) | TrLoss:{tl:.4f} TrAcc:{ta:.4f} | "
        f"ValLoss:{vl:.4f} ValAcc:{va:.4f} MacroPrec:{vp:.4f} MacroRec:{vr:.4f} MacroF1:{vf1:.4f}")
    log(f"  NoDR:{r_cls[0]:.4f} Mild:{r_cls[1]:.4f} Mod:{r_cls[2]:.4f} "
        f"Sev:{r_cls[3]:.4f} PDR:{r_cls[4]:.4f}")
    if vf1 > best_f1:
        best_f1 = vf1
        torch.save(model.state_dict(), BEST_M22B_PATH)
        log(f"  --> New best saved (MacroF1={best_f1:.4f})")
        no_imp = 0
    else:
        no_imp += 1
        if no_imp >= patience:
            log(f"Early stopping at S2 epoch {epoch} (no F1 gain for {patience} epochs)")
            break

# ── STEP 7: TRAINING CURVES ───────────────────────────────────────────────────
log("\n== STEP 7: Saving training curves ==")
ep = range(1, len(history['train_loss']) + 1)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].plot(ep, history['train_loss'], 'b-o', label='Train Loss')
axes[0].plot(ep, history['val_loss'],   'r-s', label='Val Loss')
axes[0].axvline(x=STAGE1 + 0.5, color='gray', linestyle='--', label='Stage 2 Start')
axes[0].set_title('Exp B Loss'); axes[0].set_xlabel('Epoch')
axes[0].legend(); axes[0].grid(True, alpha=0.4)
axes[1].plot(ep, history['train_acc'], 'b-o', label='Train Acc')
axes[1].plot(ep, history['val_acc'],   'r-s', label='Val Acc')
axes[1].plot(ep, history['val_f1'],    'g-^', label='Val Macro F1')
axes[1].axvline(x=STAGE1 + 0.5, color='gray', linestyle='--', label='Stage 2 Start')
axes[1].set_title('Exp B Accuracy / Macro F1'); axes[1].set_xlabel('Epoch')
axes[1].legend(); axes[1].grid(True, alpha=0.4)
axes[2].plot(ep, history['val_recall'],    'm-o', label='Macro Recall')
axes[2].plot(ep, history['severe_recall'], 'r-s', label='Severe Recall')
axes[2].plot(ep, history['pdr_recall'],    'k-^', label='PDR Recall')
axes[2].axvline(x=STAGE1 + 0.5, color='gray', linestyle='--', label='Stage 2 Start')
axes[2].set_title('Exp B Per-class Recall'); axes[2].set_xlabel('Epoch')
axes[2].legend(); axes[2].grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "training_curves_b.png"), dpi=300)
plt.close()

# ── STEP 8: FINAL EVALUATION ON BEST CHECKPOINT ──────────────────────────────
log("\n== STEP 8: Final evaluation on best Exp B checkpoint ==")
best_model = efficientnet_b0(weights=None)
best_model.classifier = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_features, 5))
best_model.load_state_dict(torch.load(BEST_M22B_PATH, map_location=device, weights_only=True))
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
p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
    all_targets, all_preds, average=None, labels=[0,1,2,3,4], zero_division=0)
cm = confusion_matrix(all_targets, all_preds, labels=[0,1,2,3,4])

# Confusion matrix plot
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=[CLASS_NAMES[c] for c in range(5)],
            yticklabels=[CLASS_NAMES[c] for c in range(5)], ax=ax)
ax.set_title('M2.2 Exp B — Focal Loss Confusion Matrix', fontsize=13, fontweight='bold')
ax.set_xlabel('Predicted'); ax.set_ylabel('True')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix_b.png"), dpi=300)
plt.close()

# ── CLASSIFICATION REPORT ─────────────────────────────────────────────────────
report_lines = [
    "M2.2 EXPERIMENT B — CLASSIFICATION REPORT",
    "==========================================",
    "Loss: FocalLoss(gamma=2, alpha=M2_class_weights)",
    "Sampler: shuffle=True (same as M2, no WeightedRandomSampler)",
    "Augmentation: identical to M2",
    "",
    f"Accuracy       : {val_acc:.4f} ({val_acc*100:.2f}%)",
    f"Macro Precision: {p_macro:.4f}",
    f"Macro Recall   : {r_macro:.4f}",
    f"Macro F1       : {f1_macro:.4f}",
    "",
    f"{'Class':<20} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Sup':>5}",
    "-" * 48,
]
for c in range(5):
    report_lines.append(
        f"  {CLASS_NAMES[c]:<18} {p_cls[c]:>6.4f} {r_cls[c]:>6.4f} {f1_cls[c]:>6.4f} {sup_cls[c]:>5}")
report_lines += ["", "CONFUSION MATRIX", np.array2string(cm)]
report_text = "\n".join(report_lines)
with open(os.path.join(OUT_DIR, "classification_report_b.txt"), "w", encoding="utf-8") as f:
    f.write(report_text)
log(report_text)

# ── STEP 9: HIGH-RISK ERROR ANALYSIS ─────────────────────────────────────────
log("\n== STEP 9: High-Risk Error Analysis ==")
log("Actual Proliferative DR predicted as:")
pdr_idx = np.where(all_targets == 4)[0]
for pred_cls in range(5):
    n = int(np.sum(all_preds[pdr_idx] == pred_cls))
    log(f"  -> {CLASS_NAMES[pred_cls]}: {n}")
log("Actual Severe DR predicted as:")
sev_idx = np.where(all_targets == 3)[0]
for pred_cls in range(5):
    n = int(np.sum(all_preds[sev_idx] == pred_cls))
    log(f"  -> {CLASS_NAMES[pred_cls]}: {n}")

# ── STEP 10: M2 vs Exp A vs Exp B COMPARISON ─────────────────────────────────
M2_ACC  = 0.806223; M2_PREC = 0.667164; M2_REC  = 0.698542; M2_F1   = 0.671234
M2_NODR = 0.975000; M2_MILD = 0.735294; M2_MOD  = 0.625668
M2_SEV  = 0.638889; M2_PDR  = 0.517857

# Exp A results (from completed run)
EA_ACC  = 0.813297; EA_PREC = 0.648500; EA_REC  = 0.672700; EA_F1   = 0.657400
EA_NODR = 0.961100; EA_MILD = 0.720600; EA_MOD  = 0.727300
EA_SEV  = 0.472200; EA_PDR  = 0.482100

comp_lines = [
    "M2 vs Exp A (Sampler) vs Exp B (Focal Loss) COMPARISON",
    "=======================================================",
    f"{'Metric':<25} {'M2':>8} {'Exp A':>8} {'Exp B':>8} {'B-M2':>8}",
    "-" * 62,
    f"{'Accuracy':<25} {M2_ACC:>8.4f} {EA_ACC:>8.4f} {val_acc:>8.4f} {val_acc-M2_ACC:>+8.4f}",
    f"{'Macro Precision':<25} {M2_PREC:>8.4f} {EA_PREC:>8.4f} {p_macro:>8.4f} {p_macro-M2_PREC:>+8.4f}",
    f"{'Macro Recall':<25} {M2_REC:>8.4f} {EA_REC:>8.4f} {r_macro:>8.4f} {r_macro-M2_REC:>+8.4f}",
    f"{'Macro F1':<25} {M2_F1:>8.4f} {EA_F1:>8.4f} {f1_macro:>8.4f} {f1_macro-M2_F1:>+8.4f}",
    f"{'No DR Recall':<25} {M2_NODR:>8.4f} {EA_NODR:>8.4f} {r_cls[0]:>8.4f} {r_cls[0]-M2_NODR:>+8.4f}",
    f"{'Mild Recall':<25} {M2_MILD:>8.4f} {EA_MILD:>8.4f} {r_cls[1]:>8.4f} {r_cls[1]-M2_MILD:>+8.4f}",
    f"{'Moderate Recall':<25} {M2_MOD:>8.4f} {EA_MOD:>8.4f} {r_cls[2]:>8.4f} {r_cls[2]-M2_MOD:>+8.4f}",
    f"{'Severe Recall':<25} {M2_SEV:>8.4f} {EA_SEV:>8.4f} {r_cls[3]:>8.4f} {r_cls[3]-M2_SEV:>+8.4f}",
    f"{'Proliferative Recall':<25} {M2_PDR:>8.4f} {EA_PDR:>8.4f} {r_cls[4]:>8.4f} {r_cls[4]-M2_PDR:>+8.4f}",
]
comp_text = "\n".join(comp_lines)
with open(os.path.join(OUT_DIR, "comparison_with_m2_expb.txt"), "w", encoding="utf-8") as f:
    f.write(comp_text)
log("\n" + comp_text)

# ── TRAINING SUMMARY ──────────────────────────────────────────────────────────
summary_lines = [
    "M2.2 EXPERIMENT B TRAINING SUMMARY",
    "====================================",
    f"Architecture    : EfficientNet-B0 + Dropout(0.2) + Linear({in_features},5)",
    f"Checkpoint      : {BEST_M22B_PATH}",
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
    f"  Sampler    : shuffle=True (identical to M2)",
    f"  Loss       : FocalLoss(gamma=2.0, alpha={base_weights.round(4).tolist()})",
    f"  Stage 1    : {STAGE1} epochs, AdamW lr=1e-3, backbone frozen (identical to M2)",
    f"  Stage 2    : up to {STAGE2} epochs, AdamW lr=1e-4, CosineAnnealingLR, patience={patience} (identical to M2)",
    f"  Augment    : Rotation(10) + ColorJitter(0.08). HFlip DISABLED. (identical to M2)",
    "",
    "SINGLE CONTROLLED CHANGE vs M2",
    "  Loss function: CrossEntropyLoss -> FocalLoss(gamma=2)",
    "  Everything else is identical to M2.",
    "",
    f"Python     : {sys.version.split()[0]}",
    f"PyTorch    : {torch.__version__}",
    f"Torchvision: {torchvision.__version__}",
    f"CUDA       : {torch.cuda.is_available()}",
]
summary_text = "\n".join(summary_lines)
with open(os.path.join(OUT_DIR, "training_summary_b.txt"), "w", encoding="utf-8") as f:
    f.write(summary_text)
log("\n" + summary_text)

# ── STEP 11: RECOMMENDATION ───────────────────────────────────────────────────
pdr_improved = r_cls[4] > M2_PDR
sev_improved = r_cls[3] > M2_SEV
rec_improved = r_macro  > M2_REC
f1_improved  = f1_macro > M2_F1
nodr_ok      = r_cls[0] >= 0.90

if pdr_improved and rec_improved and f1_improved and nodr_ok:
    recommendation = "M2.2 EXP B IS BETTER -- READY FOR M3 COMPATIBILITY TEST"
elif pdr_improved and rec_improved and not f1_improved:
    recommendation = "EXP B IMPROVES RECALL BUT F1 TRADEOFF -- MANUAL REVIEW NEEDED"
elif pdr_improved and f1_improved and not rec_improved:
    recommendation = "EXP B IMPROVES PDR AND F1 -- MANUAL REVIEW NEEDED (recall tradeoff)"
else:
    recommendation = "KEEP M2 -- EXP B DID NOT IMPROVE SUFFICIENTLY"

final_lines = [
    "",
    "=" * 56,
    "M2.2 EXPERIMENT B COMPLETE",
    "=" * 56,
    "",
    "M2 BASELINE:",
    f"  Accuracy            : {M2_ACC*100:.2f}%",
    f"  Macro F1            : {M2_F1:.4f}",
    f"  Macro Recall        : {M2_REC:.4f}",
    f"  Severe Recall       : {M2_SEV:.4f}",
    f"  Proliferative Recall: {M2_PDR:.4f}",
    "",
    "EXP B (Focal Loss):",
    f"  Accuracy            : {val_acc*100:.2f}%",
    f"  Macro F1            : {f1_macro:.4f}",
    f"  Macro Recall        : {r_macro:.4f}",
    f"  Severe Recall       : {r_cls[3]:.4f}",
    f"  Proliferative Recall: {r_cls[4]:.4f}",
    "",
    "CHANGE (Exp B - M2):",
    f"  Accuracy            : {val_acc-M2_ACC:+.4f}",
    f"  Macro F1            : {f1_macro-M2_F1:+.4f}",
    f"  Macro Recall        : {r_macro-M2_REC:+.4f}",
    f"  Severe Recall       : {r_cls[3]-M2_SEV:+.4f}",
    f"  Proliferative Recall: {r_cls[4]-M2_PDR:+.4f}",
    "",
    f"RECOMMENDATION: {recommendation}",
    "=" * 56,
]
final_text = "\n".join(final_lines)
log(final_text)
with open(os.path.join(OUT_DIR, "comparison_with_m2_expb.txt"), "a", encoding="utf-8") as f:
    f.write("\n\n" + final_text)

# ── FINAL SAFETY CHECK ────────────────────────────────────────────────────────
assert os.path.exists(M2_CKPT_PATH), "ERROR: M2 checkpoint missing!"
log(f"\nM2 checkpoint safety check: EXISTS at {M2_CKPT_PATH}")
log("M2.2 Experiment B complete.")
