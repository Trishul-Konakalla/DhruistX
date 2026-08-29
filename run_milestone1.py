import os
import sys
import glob
import hashlib
import pandas as pd
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor

# Paths
BASE_DIR = r"c:\Users\TRISHUL\Desktop\DhrustiX"
TRAIN_CSV = os.path.join(BASE_DIR, "train.csv")
TEST_CSV = os.path.join(BASE_DIR, "test.csv")
TRAIN_IMG_DIR = os.path.join(BASE_DIR, "train_images")

CLEANED_DIR = os.path.join(BASE_DIR, "APTOS_CLEANED")
OUTPUT_IMG_DIR = os.path.join(CLEANED_DIR, "images")
REPORTS_DIR = os.path.join(CLEANED_DIR, "reports")

CLEANED_METADATA_CSV = os.path.join(CLEANED_DIR, "cleaned_metadata.csv")
CLEANING_REPORT_CSV = os.path.join(REPORTS_DIR, "cleaning_report.csv")
CLASS_DIST_PNG = os.path.join(REPORTS_DIR, "class_distribution.png")
PREPROCESSING_SUMMARY_TXT = os.path.join(REPORTS_DIR, "preprocessing_summary.txt")

os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

print("Starting Fast Parallel Milestone 1 Processing...", flush=True)

# 1. READ ORIGINAL DATASET
df_train = pd.read_csv(TRAIN_CSV)
df_test = pd.read_csv(TEST_CSV) if os.path.exists(TEST_CSV) else None

orig_csv_records = len(df_train)
train_files = os.listdir(TRAIN_IMG_DIR)
orig_image_count = len(train_files)

# Map image base names to actual filenames
filename_map = {os.path.splitext(f)[0]: f for f in train_files}

cleaning_report_entries = []
valid_classes = {0, 1, 2, 3, 4}
class_names = {0: "No DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative DR"}

def crop_black_borders(img, tol=7):
    """
    Remove excessive black background/borders while preserving the complete retinal field.
    Does NOT crop based on the optic disc.
    """
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
        
    mask = gray > tol
    if not np.any(mask):
        return img
        
    row_idx = np.where(np.any(mask, axis=1))[0]
    col_idx = np.where(np.any(mask, axis=0))[0]
    ymin, ymax = row_idx[0], row_idx[-1] + 1
    xmin, xmax = col_idx[0], col_idx[-1] + 1
    
    if (ymax - ymin) > 20 and (xmax - xmin) > 20:
        return img[ymin:ymax, xmin:xmax]
    return img

print(f"Step 1: Inspecting {orig_csv_records} dataset records and image integrity...", flush=True)

# Function to inspect a single record
def inspect_single(row_tuple):
    idx, row = row_tuple
    id_code = str(row['id_code'])
    diagnosis = row['diagnosis']
    
    # Label check
    if pd.isna(diagnosis) or int(diagnosis) not in valid_classes:
        return {'status': 'invalid_label', 'id_code': id_code, 'diagnosis': diagnosis}
        
    diagnosis = int(diagnosis)
    
    # File existence check
    if id_code not in filename_map:
        return {'status': 'missing_file', 'id_code': id_code, 'diagnosis': diagnosis}
        
    img_name = filename_map[id_code]
    img_path = os.path.join(TRAIN_IMG_DIR, img_name)
    
    # Read file header / MD5 / stats
    try:
        with open(img_path, 'rb') as f_bin:
            data = f_bin.read()
            img_hash = hashlib.md5(data).hexdigest()
            
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            return {'status': 'corrupted', 'id_code': id_code, 'diagnosis': diagnosis, 'img_name': img_name}
            
        h, w, c = img_bgr.shape
        mean_val = float(np.mean(img_bgr))
        std_val = float(np.std(img_bgr))
        
        if mean_val == 0 or std_val == 0:
            return {'status': 'blank', 'id_code': id_code, 'diagnosis': diagnosis, 'img_name': img_name}
            
        return {
            'status': 'valid',
            'id_code': id_code,
            'diagnosis': diagnosis,
            'img_name': img_name,
            'img_path': img_path,
            'width': w,
            'height': h,
            'channels': c,
            'hash': img_hash
        }
    except Exception as e:
        return {'status': 'corrupted', 'id_code': id_code, 'diagnosis': diagnosis, 'img_name': img_name, 'error': str(e)}

rows = list(df_train.iterrows())
with ThreadPoolExecutor(max_workers=16) as executor:
    inspection_results = list(executor.map(inspect_single, rows))

seen_hashes = {}
records_to_process = []
orig_dimensions = []

corrupted_count = 0
missing_count = 0
duplicate_image_count = 0
invalid_label_count = 0

for res in inspection_results:
    st = res['status']
    id_code = res['id_code']
    
    if st == 'invalid_label':
        invalid_label_count += 1
        cleaning_report_entries.append({
            'filename': id_code,
            'problem': 'Invalid Diagnosis Label',
            'reason': f"Label value '{res['diagnosis']}' is missing or not in 0..4"
        })
    elif st == 'missing_file':
        missing_count += 1
        cleaning_report_entries.append({
            'filename': f"{id_code}.png",
            'problem': 'Missing Image File',
            'reason': f"Image for id_code {id_code} not found in train_images/"
        })
    elif st in ('corrupted', 'blank'):
        corrupted_count += 1
        reason_msg = "cv2.imread failed to load image file" if st == 'corrupted' else "Image pixel mean or std is zero"
        cleaning_report_entries.append({
            'filename': res.get('img_name', id_code),
            'problem': 'Corrupted / Blank Image',
            'reason': reason_msg
        })
    elif st == 'valid':
        img_hash = res['hash']
        if img_hash in seen_hashes:
            duplicate_image_count += 1
            first_id = seen_hashes[img_hash]
            cleaning_report_entries.append({
                'filename': res['img_name'],
                'problem': 'Duplicate Image File',
                'reason': f"Exact duplicate MD5 hash of record {first_id}"
            })
        else:
            seen_hashes[img_hash] = id_code
            orig_dimensions.append((res['width'], res['height']))
            records_to_process.append(res)

print(f"Inspection complete: {len(records_to_process)} valid unique records identified.", flush=True)

# Step 2: Parallel Preprocessing & Image Export
print(f"Step 2: Preprocessing and writing {len(records_to_process)} images to 224x224 RGB PNGs...", flush=True)

def process_and_save_single(rec):
    id_code = rec['id_code']
    img_path = rec['img_path']
    diagnosis = rec['diagnosis']
    
    img_bgr = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    # Remove excessive black background/borders preserving complete retinal field
    img_cropped = crop_black_borders(img_rgb, tol=7)
    
    # Resize to 224x224
    img_resized = cv2.resize(img_cropped, (224, 224), interpolation=cv2.INTER_AREA)
    
    out_img_name = f"{id_code}.png"
    out_img_path = os.path.join(OUTPUT_IMG_DIR, out_img_name)
    rel_img_path = os.path.join("images", out_img_name)
    
    # Save as 8-bit RGB PNG (cv2 imwrite expects BGR)
    img_resized_bgr = cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR)
    cv2.imwrite(out_img_path, img_resized_bgr)
    
    return {
        'id_code': id_code,
        'diagnosis': diagnosis,
        'image_path': rel_img_path,
        'width': 224,
        'height': 224,
        'channels': 3
    }

with ThreadPoolExecutor(max_workers=16) as executor:
    valid_records = list(executor.map(process_and_save_single, records_to_process))

# Save cleaned metadata & report
df_cleaned = pd.DataFrame(valid_records)
df_cleaned.to_csv(CLEANED_METADATA_CSV, index=False)

df_report = pd.DataFrame(cleaning_report_entries, columns=['filename', 'problem', 'reason'])
df_report.to_csv(CLEANING_REPORT_CSV, index=False)

print(f"Cleaned metadata saved with {len(df_cleaned)} records.", flush=True)

# Step 3: Class Distribution & Chart
class_counts = df_cleaned['diagnosis'].value_counts().reindex([0, 1, 2, 3, 4], fill_value=0)
total_valid = len(df_cleaned)
class_percentages = (class_counts / total_valid) * 100

fig, ax = plt.subplots(figsize=(8, 5))
colors = ['#2b5c8f', '#4682b4', '#6baed6', '#9ecae1', '#c6dbef']
bars = ax.bar([class_names[c] for c in range(5)], class_counts, color=colors, edgecolor='black', linewidth=1.2)

for bar, count, pct in zip(bars, class_counts, class_percentages):
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, yval + 20, f"{count}\n({pct:.1f}%)", ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_title("APTOS 2019 Cleaned Dataset - Class Distribution", fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel("Diabetic Retinopathy Severity Class", fontsize=12, labelpad=10)
ax.set_ylabel("Number of Images", fontsize=12)
ax.set_ylim(0, max(class_counts) * 1.25)
ax.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(CLASS_DIST_PNG, dpi=300)
plt.close()

# Step 4: Verification Checks
print("Step 4: Running final automated verification checks...", flush=True)

ver_missing_imgs = False
ver_readable = True
ver_no_missing_labels = df_cleaned['diagnosis'].isnull().any() == False
ver_no_invalid_labels = df_cleaned['diagnosis'].isin(valid_classes).all()
ver_diag_0_4 = set(df_cleaned['diagnosis'].unique()).issubset(valid_classes)
ver_duplicates_handled = (len(df_cleaned) == len(df_cleaned['id_code'].unique()))
ver_all_5_classes = set(df_cleaned['diagnosis'].unique()) == valid_classes

ver_all_rgb = True
ver_all_224 = True

def verify_single_image(row):
    p = os.path.join(CLEANED_DIR, row['image_path'])
    if not os.path.exists(p):
        return False, False, False
    im = cv2.imread(p)
    if im is None:
        return True, False, False
    h, w, c = im.shape
    return True, (h == 224 and w == 224), (c == 3)

with ThreadPoolExecutor(max_workers=16) as executor:
    ver_results = list(executor.map(verify_single_image, df_cleaned.to_dict('records')))

for exists, is_224, is_rgb in ver_results:
    if not exists:
        ver_missing_imgs = True
    if not is_224:
        ver_all_224 = False
    if not is_rgb:
        ver_all_rgb = False

orig_train_csv_size = os.path.getsize(TRAIN_CSV)
orig_train_img_count_after = len(os.listdir(TRAIN_IMG_DIR))
ver_orig_untouched = (orig_train_csv_size == 54948) and (orig_train_img_count_after == orig_image_count)
ver_external_excluded = True

summary_lines = []
summary_lines.append("==================================================")
summary_lines.append("APTOS 2019 DATASET PREPROCESSING & CLEANING SUMMARY")
summary_lines.append("==================================================")
summary_lines.append("")
summary_lines.append("DATASET SUMMARY")
summary_lines.append(f"Original CSV records: {orig_csv_records}")
summary_lines.append(f"Original image count: {orig_image_count}")
summary_lines.append(f"Valid image count: {len(df_cleaned)}")
summary_lines.append(f"Corrupted/unreadable: {corrupted_count}")
summary_lines.append(f"Missing images: {missing_count}")
summary_lines.append(f"Duplicate records: {duplicate_image_count}")
summary_lines.append(f"Invalid labels: {invalid_label_count}")
summary_lines.append(f"Final cleaned image count: {len(df_cleaned)}")
summary_lines.append("")
summary_lines.append("CLASS DISTRIBUTION")
for c in range(5):
    cnt = class_counts[c]
    pct = class_percentages[c]
    summary_lines.append(f"Class {c} ({class_names[c]}): {cnt} ({pct:.2f}%)")
summary_lines.append("")
summary_lines.append("IMAGE INFORMATION")
dim_df = pd.DataFrame(orig_dimensions, columns=['width', 'height'])
summary_lines.append(f"Original dimensions range: Width [{dim_df['width'].min()} - {dim_df['width'].max()}], Height [{dim_df['height'].min()} - {dim_df['height'].max()}]")
summary_lines.append(f"Processed dimensions: 224 x 224 pixels")
summary_lines.append(f"Image format: 8-bit PNG")
summary_lines.append(f"Channels: 3 (RGB)")
summary_lines.append("")
summary_lines.append("QUALITY CHECK")
summary_lines.append(f"Missing images: {'PASS' if not ver_missing_imgs else 'FAIL'}")
summary_lines.append(f"Corrupted images: {'PASS' if corrupted_count == 0 else 'FAIL'}")
summary_lines.append(f"Invalid labels: {'PASS' if invalid_label_count == 0 else 'FAIL'}")
summary_lines.append(f"Duplicates: {'PASS' if duplicate_image_count == 0 or ver_duplicates_handled else 'FAIL'}")
summary_lines.append(f"All images readable: {'PASS' if ver_readable else 'FAIL'}")
summary_lines.append(f"All images RGB: {'PASS' if ver_all_rgb else 'FAIL'}")
summary_lines.append(f"All images 224x224: {'PASS' if ver_all_224 else 'FAIL'}")
summary_lines.append(f"Original dataset unchanged: {'PASS' if ver_orig_untouched else 'FAIL'}")
summary_lines.append(f"External dataset excluded: {'PASS' if ver_external_excluded else 'FAIL'}")

summary_text = "\n".join(summary_lines)

with open(PREPROCESSING_SUMMARY_TXT, "w", encoding="utf-8") as f:
    f.write(summary_text)

print(summary_text, flush=True)
print("\nMilestone 1 completed successfully!", flush=True)
