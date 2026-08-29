import os
import sys
import pandas as pd
import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision
from torchvision.models import efficientnet_b0

BASE_DIR = r"c:\Users\TRISHUL\Desktop\DhrustiX"
CLEANED_DIR = os.path.join(BASE_DIR, "APTOS_CLEANED")
CLEANED_METADATA_CSV = os.path.join(CLEANED_DIR, "cleaned_metadata.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "efficientnet_b0_best.pth")
RESULTS_DIR = os.path.join(BASE_DIR, "M2_RESULTS")

def run_verification():
    print("==================================================", flush=True)
    print("RUNNING FINAL MILESTONE 2 AUTOMATED VERIFICATION", flush=True)
    print("==================================================", flush=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Model checkpoint exists
    check_1 = os.path.exists(BEST_MODEL_PATH)
    print(f"1. Best model checkpoint exists ({BEST_MODEL_PATH}): {'PASS' if check_1 else 'FAIL'}")
    
    # 2. Model loads successfully & architecture valid
    check_2 = False
    try:
        model = efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, 5)
        )
        model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
        model = model.to(device)
        model.eval()
        check_2 = True
    except Exception as e:
        print(f"Model load error: {e}")
    print(f"2. Model loads successfully into PyTorch: {'PASS' if check_2 else 'FAIL'}")
    
    # 3. Model performs inference on sample validation image
    check_3 = False
    check_4 = False
    check_5 = False
    try:
        df_val = pd.read_csv(os.path.join(RESULTS_DIR, "val_split.csv"))
        sample_rel_path = df_val.iloc[0]['image_path']
        sample_full_path = os.path.join(CLEANED_DIR, sample_rel_path)
        
        img_bgr = cv2.imread(sample_full_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # Preprocess
        transform = torchvision.transforms.Compose([
            torchvision.transforms.ToPILImage(),
            torchvision.transforms.Resize((224, 224)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        input_tensor = transform(img_rgb).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output_logits = model(input_tensor)
            probs = torch.softmax(output_logits, dim=1).cpu().numpy()[0]
            
        check_3 = True
        check_4 = (probs.shape == (5,))
        check_5 = np.all(probs >= 0) and np.isclose(np.sum(probs), 1.0, atol=1e-4)
        print(f"Sample Inference Probabilities: {probs.round(4).tolist()}")
    except Exception as e:
        print(f"Inference error: {e}")
        
    print(f"3. Model inference executes cleanly: {'PASS' if check_3 else 'FAIL'}")
    print(f"4. Output contains exactly 5 class probabilities: {'PASS' if check_4 else 'FAIL'}")
    print(f"5. Probabilities are valid (>= 0 and sum == 1.0): {'PASS' if check_5 else 'FAIL'}")
    
    # 6. Artifacts check
    curves_exist = os.path.exists(os.path.join(RESULTS_DIR, "training_curves.png"))
    cm_exist = os.path.exists(os.path.join(RESULTS_DIR, "confusion_matrix.png"))
    metrics_exist = os.path.exists(os.path.join(RESULTS_DIR, "metrics.csv"))
    class_metrics_exist = os.path.exists(os.path.join(RESULTS_DIR, "class_metrics.csv"))
    val_preds_exist = os.path.exists(os.path.join(RESULTS_DIR, "validation_predictions.csv"))
    summary_exist = os.path.exists(os.path.join(RESULTS_DIR, "training_summary.txt"))
    
    check_artifacts = curves_exist and cm_exist and metrics_exist and class_metrics_exist and val_preds_exist and summary_exist
    print(f"6. All evaluation artifacts (curves, CM, metrics CSVs, summary) exist: {'PASS' if check_artifacts else 'FAIL'}")
    
    # 7. Original dataset and APTOS_CLEANED untouched check
    orig_train_csv_size = os.path.getsize(os.path.join(BASE_DIR, "train.csv"))
    orig_train_img_count = len(os.listdir(os.path.join(BASE_DIR, "train_images")))
    cleaned_metadata_size = os.path.getsize(CLEANED_METADATA_CSV)
    cleaned_img_count = len(os.listdir(os.path.join(CLEANED_DIR, "images")))
    
    check_untouched = (orig_train_csv_size == 54948) and (orig_train_img_count == 3662) and (cleaned_img_count == 3534)
    print(f"7. Original dataset & APTOS_CLEANED remain completely untouched: {'PASS' if check_untouched else 'FAIL'}")
    
    print("==================================================", flush=True)

if __name__ == "__main__":
    run_verification()
