import os
import sys
import time
import random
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
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

num_cores = os.cpu_count() or 8
torch.set_num_threads(num_cores)

# 0. LOGGING UTILITY
BASE_DIR = r"c:\Users\TRISHUL\Desktop\DhrustiX"
RESULTS_DIR = os.path.join(BASE_DIR, "M2_RESULTS")
os.makedirs(RESULTS_DIR, exist_ok=True)
TRAIN_LOG_TXT = os.path.join(RESULTS_DIR, "train_log.txt")

with open(TRAIN_LOG_TXT, "w", encoding="utf-8") as f:
    f.write("Starting DhrustiX Milestone 2 Optimized Training...\n")

def log_print(msg=""):
    print(msg, flush=True)
    with open(TRAIN_LOG_TXT, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")

# RANDOM SEEDS & REPRODUCIBILITY
RANDOM_SEED = 42
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

seed_everything(RANDOM_SEED)

CLEANED_DIR = os.path.join(BASE_DIR, "APTOS_CLEANED")
CLEANED_METADATA_CSV = os.path.join(CLEANED_DIR, "cleaned_metadata.csv")

MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(MODELS_DIR, "efficientnet_b0_best.pth")
TRAIN_SPLIT_CSV = os.path.join(RESULTS_DIR, "train_split.csv")
VAL_SPLIT_CSV = os.path.join(RESULTS_DIR, "val_split.csv")

log_print("==================================================")
log_print("DhrustiX Milestone 2: EfficientNet-B0 Training")
log_print("==================================================")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log_print(f"Using device: {device} (PyTorch CPU threads: {num_cores})")

# 1. STEP 1 — INSPECT CLEANED METADATA
df_cleaned = pd.read_csv(CLEANED_METADATA_CSV)
log_print(f"Step 1: Inspecting cleaned metadata ({len(df_cleaned)} records)...")

valid_classes = {0, 1, 2, 3, 4}
assert set(df_cleaned['diagnosis'].unique()).issubset(valid_classes), "Invalid labels found in cleaned dataset!"

for idx, r in df_cleaned.iterrows():
    p = os.path.join(CLEANED_DIR, r['image_path'])
    assert os.path.exists(p), f"Image file missing: {p}"

log_print("Step 1 Inspection PASSED: All records and image paths are valid.")

# 2. STEP 2 — STRATIFIED INTERNAL TRAIN/VAL SPLIT (80/20)
log_print("Step 2: Creating 80/20 Stratified Train/Validation split...")
df_train, df_val = train_test_split(
    df_cleaned,
    test_size=0.20,
    stratify=df_cleaned['diagnosis'],
    random_state=RANDOM_SEED
)

df_train = df_train.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)

df_train.to_csv(TRAIN_SPLIT_CSV, index=False)
df_val.to_csv(VAL_SPLIT_CSV, index=False)

log_print(f"Train split size: {len(df_train)} records")
log_print(f"Validation split size: {len(df_val)} records")
log_print(f"Train class distribution: {df_train['diagnosis'].value_counts().sort_index().to_dict()}")
log_print(f"Val class distribution: {df_val['diagnosis'].value_counts().sort_index().to_dict()}")

# 3. FAST IN-MEMORY TENSOR PRE-LOADING
log_print("Pre-loading float32 tensors into RAM for fast training...")

def load_single_tensor(row_tuple):
    idx, row = row_tuple
    img_path = os.path.join(CLEANED_DIR, row['image_path'])
    img_bgr = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    return tensor, int(row['diagnosis'])

with ThreadPoolExecutor(max_workers=16) as executor:
    train_tensors = list(executor.map(load_single_tensor, list(df_train.iterrows())))
    val_tensors = list(executor.map(load_single_tensor, list(df_val.iterrows())))

class TensorDRDataset(Dataset):
    def __init__(self, tensor_tuples, transform=None):
        self.tensor_tuples = tensor_tuples
        self.transform = transform
        
    def __len__(self):
        return len(self.tensor_tuples)
        
    def __getitem__(self, idx):
        tensor, label = self.tensor_tuples[idx]
        if self.transform:
            tensor = self.transform(tensor)
        return tensor, label

# Fast Tensor transforms (NO horizontal flip)
train_transforms = transforms.Compose([
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.08, contrast=0.08),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_dataset = TensorDRDataset(train_tensors, transform=train_transforms)
val_dataset = TensorDRDataset(val_tensors, transform=val_transforms)

BATCH_SIZE = 32
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# 4. STEP 4 — CLASS IMBALANCE & LOSS WEIGHTS
log_print("Step 4: Calculating class weights from TRAINING SET ONLY...")
train_counts = df_train['diagnosis'].value_counts().sort_index().values
N_train = len(df_train)
class_weights = N_train / (5.0 * train_counts)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)

log_print(f"Class counts in training set: {train_counts}")
log_print(f"Calculated class weights: {class_weights_tensor.cpu().numpy().round(4)}")

criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

# 5. STEP 5 — BUILD EFFICIENTNET-B0 MODEL
log_print("Step 5: Building EfficientNet-B0 with pretrained weights...")
weights = EfficientNet_B0_Weights.DEFAULT
model = efficientnet_b0(weights=weights)

in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(in_features, 5)
)
model = model.to(device)

# 6. STEP 6 — 2-STAGE TRAINING WITH DYNAMIC EARLY STOPPING & CHECKPOINTING
def eval_epoch(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            running_loss += loss.item() * images.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    val_loss = running_loss / len(loader.dataset)
    val_acc = accuracy_score(all_targets, all_preds)
    _, _, val_f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='macro', zero_division=0)
    
    return val_loss, val_acc, val_f1, np.array(all_preds), np.array(all_targets), np.array(all_probs)

history = {
    'train_loss': [], 'train_acc': [],
    'val_loss': [], 'val_acc': [], 'val_macro_f1': []
}

best_macro_f1 = -1.0

# STAGE 1: Classifier Head Warmup (5 epochs)
log_print("\n--- STAGE 1: Training Classifier Head (Backbone Frozen) ---")
for param in model.features.parameters():
    param.requires_grad = False
for param in model.classifier.parameters():
    param.requires_grad = True

optimizer_stage1 = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)

STAGE1_EPOCHS = 5
for epoch in range(1, STAGE1_EPOCHS + 1):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    t0 = time.time()
    
    for images, targets in train_loader:
        images = images.to(device)
        targets = targets.to(device)
        
        optimizer_stage1.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer_stage1.step()
        
        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
        
    t_loss = running_loss / total
    t_acc = correct / total
    elapsed = time.time() - t0
    
    v_loss, v_acc, v_f1, _, _, _ = eval_epoch(model, val_loader, criterion)
    
    history['train_loss'].append(t_loss)
    history['train_acc'].append(t_acc)
    history['val_loss'].append(v_loss)
    history['val_acc'].append(v_acc)
    history['val_macro_f1'].append(v_f1)
    
    log_print(f"Stage 1 Epoch [{epoch}/{STAGE1_EPOCHS}] ({elapsed:.1f}s) -> Train Loss: {t_loss:.4f}, Train Acc: {t_acc:.4f} | Val Loss: {v_loss:.4f}, Val Acc: {v_acc:.4f}, Val Macro F1: {v_f1:.4f}")
    
    if v_f1 > best_macro_f1:
        best_macro_f1 = v_f1
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        log_print(f"  --> Saved new best checkpoint (Macro F1: {best_macro_f1:.4f})")

# STAGE 2: Fine-Tuning Upper Backbone (15 epochs)
log_print("\n--- STAGE 2: Fine-Tuning Upper Backbone Layers ---")
for param in model.features[5:].parameters():
    param.requires_grad = True

STAGE2_EPOCHS = 15
optimizer_stage2 = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-4,
    weight_decay=1e-4
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_stage2, T_max=STAGE2_EPOCHS, eta_min=1e-6)

patience = 6
no_improve_count = 0

for epoch in range(1, STAGE2_EPOCHS + 1):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    t0 = time.time()
    
    for images, targets in train_loader:
        images = images.to(device)
        targets = targets.to(device)
        
        optimizer_stage2.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer_stage2.step()
        
        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
        
    scheduler.step()
    
    t_loss = running_loss / total
    t_acc = correct / total
    elapsed = time.time() - t0
    
    v_loss, v_acc, v_f1, _, _, _ = eval_epoch(model, val_loader, criterion)
    
    history['train_loss'].append(t_loss)
    history['train_acc'].append(t_acc)
    history['val_loss'].append(v_loss)
    history['val_acc'].append(v_acc)
    history['val_macro_f1'].append(v_f1)
    
    log_print(f"Stage 2 Epoch [{epoch}/{STAGE2_EPOCHS}] ({elapsed:.1f}s) -> Train Loss: {t_loss:.4f}, Train Acc: {t_acc:.4f} | Val Loss: {v_loss:.4f}, Val Acc: {v_acc:.4f}, Val Macro F1: {v_f1:.4f}")
    
    if v_f1 > best_macro_f1:
        best_macro_f1 = v_f1
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        log_print(f"  --> Saved new best checkpoint (Macro F1: {best_macro_f1:.4f})")
        no_improve_count = 0
    else:
        no_improve_count += 1
        if no_improve_count >= patience:
            log_print(f"Early stopping triggered at Stage 2 Epoch {epoch} (no F1 improvement for {patience} epochs).")
            break

# 7. STEP 7 — PLOT TRAINING CURVES
log_print("\nStep 7: Plotting training curves...")
epochs_range = range(1, len(history['train_loss']) + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Loss plot
ax1.plot(epochs_range, history['train_loss'], 'b-o', label='Training Loss')
ax1.plot(epochs_range, history['val_loss'], 'r-s', label='Validation Loss')
ax1.axvline(x=STAGE1_EPOCHS + 0.5, color='gray', linestyle='--', label='Stage 2 Start')
ax1.set_title('Training vs Validation Loss', fontsize=12, fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.6)

# Accuracy & F1 plot
ax2.plot(epochs_range, history['train_acc'], 'b-o', label='Training Accuracy')
ax2.plot(epochs_range, history['val_acc'], 'r-s', label='Validation Accuracy')
ax2.plot(epochs_range, history['val_macro_f1'], 'g-^', label='Val Macro F1')
ax2.axvline(x=STAGE1_EPOCHS + 0.5, color='gray', linestyle='--', label='Stage 2 Start')
ax2.set_title('Training & Validation Accuracy / Macro F1', fontsize=12, fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Score')
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "training_curves.png"), dpi=300)
plt.close()

# 8. STEP 8 — FINAL EVALUATION ON BEST MODEL
log_print("\nStep 8: Evaluating BEST MODEL checkpoint on 20% internal validation set...")
best_model = efficientnet_b0(weights=None)
best_model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(in_features, 5)
)
best_model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
best_model = best_model.to(device)

val_loss, val_acc, val_macro_f1, val_preds, val_targets, val_probs = eval_epoch(best_model, val_loader, criterion)

p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(val_targets, val_preds, average='macro', zero_division=0)
p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(val_targets, val_preds, average='weighted', zero_division=0)

p_class, r_class, f1_class, support_class = precision_recall_fscore_support(val_targets, val_preds, average=None, labels=[0,1,2,3,4], zero_division=0)

cm = confusion_matrix(val_targets, val_preds, labels=[0,1,2,3,4])
spec_class = []
for i in range(5):
    tp = cm[i, i]
    fp = cm[:, i].sum() - tp
    fn = cm[i, :].sum() - tp
    tn = cm.sum() - (tp + fp + fn)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    spec_class.append(spec)

macro_spec = np.mean(spec_class)
class_names_map = {0: "No DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative DR"}

severe_recall = r_class[3]
proliferative_recall = r_class[4]

# Save global metrics CSV
global_metrics_df = pd.DataFrame([{
    'Accuracy': val_acc,
    'Macro_Precision': p_macro,
    'Macro_Recall_Sensitivity': r_macro,
    'Macro_F1': f1_macro,
    'Macro_Specificity': macro_spec,
    'Weighted_F1': f1_weighted,
    'Severe_DR_Recall': severe_recall,
    'Proliferative_DR_Recall': proliferative_recall
}])
global_metrics_df.to_csv(os.path.join(RESULTS_DIR, "metrics.csv"), index=False)

# Save per-class metrics CSV
class_metrics_data = []
for c in range(5):
    class_metrics_data.append({
        'Class': c,
        'Description': class_names_map[c],
        'Support': support_class[c],
        'Precision': p_class[c],
        'Recall_Sensitivity': r_class[c],
        'F1_Score': f1_class[c],
        'Specificity': spec_class[c]
    })
class_metrics_df = pd.DataFrame(class_metrics_data)
class_metrics_df.to_csv(os.path.join(RESULTS_DIR, "class_metrics.csv"), index=False)

# Save validation predictions CSV
val_pred_df = df_val.copy()
val_pred_df['predicted_diagnosis'] = val_preds
for c in range(5):
    val_pred_df[f'prob_class_{c}'] = val_probs[:, c]
val_pred_df.to_csv(os.path.join(RESULTS_DIR, "validation_predictions.csv"), index=False)

# Plot Confusion Matrix
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=[class_names_map[c] for c in range(5)], yticklabels=[class_names_map[c] for c in range(5)], ax=ax)
ax.set_title('EfficientNet-B0 Confusion Matrix (Validation Set)', fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Predicted Label', fontsize=12)
ax.set_ylabel('True Label', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=300)
plt.close()

# 9. ERROR ANALYSIS
error_df = val_pred_df[val_pred_df['diagnosis'] != val_pred_df['predicted_diagnosis']].copy()
error_df['error_type'] = error_df.apply(
    lambda r: 'False Negative (Severe/Proliferative DR missed)' if r['diagnosis'] in [3, 4] and r['predicted_diagnosis'] < r['diagnosis']
    else ('Adjacent Grade Error' if abs(r['diagnosis'] - r['predicted_diagnosis']) == 1 else 'General Misclassification'),
    axis=1
)
error_df.to_csv(os.path.join(RESULTS_DIR, "error_analysis.csv"), index=False)

# 10. REPRODUCIBILITY & TRAINING SUMMARY TXT
summary_lines = []
summary_lines.append("==================================================")
summary_lines.append("DHRUSTIX MILESTONE 2: TRAINING & EVALUATION SUMMARY")
summary_lines.append("==================================================")
summary_lines.append("")
summary_lines.append("MODEL INFORMATION")
summary_lines.append("Architecture: Pretrained EfficientNet-B0 + 5-Class Output Head")
summary_lines.append(f"Model Checkpoint Path: {BEST_MODEL_PATH}")
summary_lines.append(f"Image Resolution: 224 x 224 pixels")
summary_lines.append(f"Input Normalization: ImageNet (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])")
summary_lines.append("")
summary_lines.append("DATASET & SPLIT INFORMATION")
summary_lines.append(f"Cleaned APTOS Records: {len(df_cleaned)}")
summary_lines.append(f"Train Split (80%): {len(df_train)} images")
summary_lines.append(f"Validation Split (20%): {len(df_val)} images")
summary_lines.append(f"Random Seed: {RANDOM_SEED}")
summary_lines.append("")
summary_lines.append("TRAINING CONFIGURATION")
summary_lines.append(f"Device: {device} (PyTorch CPU threads: {num_cores})")
if torch.cuda.is_available():
    summary_lines.append(f"GPU Name: {torch.cuda.get_device_name(0)}")
summary_lines.append(f"Batch Size: {BATCH_SIZE}")
summary_lines.append(f"Stage 1 Epochs (Head Warmup): {STAGE1_EPOCHS} (LR=1e-3)")
summary_lines.append(f"Stage 2 Epochs (Fine-Tuning): {STAGE2_EPOCHS} (LR=1e-4 with CosineAnnealingLR)")
summary_lines.append(f"Optimizer: AdamW (weight_decay=1e-4)")
summary_lines.append(f"Loss Function: Class-Weighted CrossEntropyLoss")
summary_lines.append(f"Class Weights (Train Only): {class_weights_tensor.cpu().numpy().round(4).tolist()}")
summary_lines.append(f"Augmentations: Conservative (Rotation <= 10 deg, ColorJitter <= 0.08). Horizontal Flip DISABLED.")
summary_lines.append("")
summary_lines.append("EVALUATION RESULTS (BEST MODEL ON 20% VAL SET)")
summary_lines.append(f"Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
summary_lines.append(f"Macro Precision: {p_macro:.4f}")
summary_lines.append(f"Macro Recall / Sensitivity: {r_macro:.4f}")
summary_lines.append(f"Macro F1 Score: {f1_macro:.4f}")
summary_lines.append(f"Macro Specificity: {macro_spec:.4f}")
summary_lines.append(f"Weighted F1 Score: {f1_weighted:.4f}")
summary_lines.append(f"Severe DR Recall (Class 3): {severe_recall:.4f} ({severe_recall*100:.2f}%)")
summary_lines.append(f"Proliferative DR Recall (Class 4): {proliferative_recall:.4f} ({proliferative_recall*100:.2f}%)")
summary_lines.append("")
summary_lines.append("PER-CLASS METRICS")
summary_lines.append(class_metrics_df.to_string(index=False))
summary_lines.append("")
summary_lines.append("CONFUSION MATRIX")
summary_lines.append(np.array2string(cm))
summary_lines.append("")
summary_lines.append("MEDICAL SCREENING ERROR ANALYSIS")
summary_lines.append(f"Total Validation Misclassifications: {len(error_df)} / {len(df_val)} ({len(error_df)/len(df_val)*100:.1f}%)")
fn_high = len(error_df[error_df['error_type'] == 'False Negative (Severe/Proliferative DR missed)'])
summary_lines.append(f"False Negatives on Severe/Proliferative DR (Class 3 & 4): {fn_high}")
adj_err = len(error_df[error_df['error_type'] == 'Adjacent DR Grade Misclassifications'])
summary_lines.append(f"Adjacent DR Grade Misclassifications (e.g. Mild vs Moderate): {adj_err}")
summary_lines.append("")
summary_lines.append("REPRODUCIBILITY METADATA")
summary_lines.append(f"Python Version: {sys.version.split()[0]}")
summary_lines.append(f"PyTorch Version: {torch.__version__}")
summary_lines.append(f"Torchvision Version: {torchvision.__version__}")

summary_text = "\n".join(summary_lines)

with open(os.path.join(RESULTS_DIR, "training_summary.txt"), "w", encoding="utf-8") as f:
    f.write(summary_text)

log_print("\n" + summary_text)
log_print("\nMilestone 2 Model Training & Evaluation completed successfully!")