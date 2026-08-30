import pandas as pd
import os

BASE_DIR = r"C:\Users\TRISHUL\Desktop\DhrustiX"
df = pd.read_csv(os.path.join(BASE_DIR, "APTOS_CLEANED", "cleaned_metadata.csv"))
print("Total records:", len(df))
counts = df['diagnosis'].value_counts().sort_index()
print(counts)
labels = {0:'No DR',1:'Mild',2:'Moderate',3:'Severe',4:'Proliferative DR'}
print("\nClass breakdown:")
for c, n in counts.items():
    print(f"  Class {c} ({labels[c]}): {n} ({n/len(df)*100:.1f}%)")

# Also check M2 train split
train_csv = os.path.join(BASE_DIR, "M2_RESULTS", "train_split.csv")
val_csv   = os.path.join(BASE_DIR, "M2_RESULTS", "val_split.csv")
if os.path.exists(train_csv):
    df_tr = pd.read_csv(train_csv)
    df_vl = pd.read_csv(val_csv)
    print("\nM2 Train split counts:", df_tr['diagnosis'].value_counts().sort_index().to_dict())
    print("M2 Val   split counts:", df_vl['diagnosis'].value_counts().sort_index().to_dict())
