"""Controlled M2.1 Experiment A for DhrustiX.

Run this only in the original PyTorch environment, from the project root:
    <python> train_m21_experiment.py
It never writes into M2_RESULTS or replaces the M2 checkpoint.
"""
import csv, hashlib, os, platform, random, shutil, sys
from pathlib import Path
import cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, seaborn as sns
import torch, torch.nn as nn, torchvision
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "APTOS_CLEANED"; M2 = ROOT / "M2_RESULTS"; OUT = ROOT / "M2_1_RESULTS"
MODEL_PATH = ROOT / "models" / "efficientnet_b0_m21_best.pth"
SEED, BATCH, WARMUP_EPOCHS, MAX_EPOCHS, PATIENCE = 42, 32, 3, 30, 7
CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]

def seed_all():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def sha256(path):
    d=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): d.update(b)
    return d.hexdigest()

def leakage_check(train, val):
    for df, name in [(train,"train"),(val,"validation")]:
        if df.id_code.duplicated().any() or df.image_path.duplicated().any():
            raise RuntimeError(f"Duplicate ID/path within {name} split")
        if not df.image_path.map(lambda p:(DATA/p).is_file()).all(): raise RuntimeError(f"Missing image in {name}")
    if set(train.id_code)&set(val.id_code) or set(train.image_path)&set(val.image_path):
        raise RuntimeError("Data leakage: train/validation ID or path overlap")
    th={sha256(DATA/p) for p in train.image_path}; vh={sha256(DATA/p) for p in val.image_path}
    if th&vh: raise RuntimeError("Data leakage: byte-identical image across splits")

class DRDataset(Dataset):
    def __init__(self, df, tfm): self.df=df.reset_index(drop=True); self.tfm=tfm
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]; bgr=cv2.imread(str(DATA/r.image_path));
        if bgr is None: raise RuntimeError(f"Unreadable image: {r.image_path}")
        return self.tfm(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)), int(r.diagnosis)

def metrics(y, p):
    pp,rr,ff,s=precision_recall_fscore_support(y,p,labels=range(5),zero_division=0)
    cm=confusion_matrix(y,p,labels=range(5)); specs=[]
    for i in range(5):
        tp=cm[i,i]; fp=cm[:,i].sum()-tp; fn=cm[i,:].sum()-tp; tn=cm.sum()-tp-fp-fn
        specs.append(tn/(tn+fp) if tn+fp else 0)
    ma=precision_recall_fscore_support(y,p,average="macro",zero_division=0)
    wf=precision_recall_fscore_support(y,p,average="weighted",zero_division=0)[2]
    return dict(Accuracy=accuracy_score(y,p),Macro_Precision=ma[0],Macro_Recall_Sensitivity=ma[1],Macro_F1=ma[2],Weighted_F1=wf,Macro_Specificity=float(np.mean(specs)),Severe_DR_Recall=rr[3],Proliferative_DR_Recall=rr[4]),pp,rr,ff,s,specs,cm

def evaluate(model, loader, loss, dev):
    model.eval(); total=0.; ys=[]; ps=[]; probs=[]
    with torch.no_grad():
        for x,y in loader:
            x,y=x.to(dev),y.to(dev); o=model(x); total+=loss(o,y).item()*len(y)
            q=o.softmax(1); ys.extend(y.cpu().numpy()); ps.extend(q.argmax(1).cpu().numpy()); probs.extend(q.cpu().numpy())
    return total/len(loader.dataset),np.array(ys),np.array(ps),np.array(probs)

def main():
    OUT.mkdir(exist_ok=True); seed_all(); dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train=pd.read_csv(M2/"train_split.csv"); val=pd.read_csv(M2/"val_split.csv")
    if (len(train),len(val)) != (2827,707): raise RuntimeError("Persisted M2 split counts are not 2827/707")
    leakage_check(train,val)
    # Dynamic, conservative retinal augmentation; flip intentionally omitted.
    train_tf=transforms.Compose([transforms.ToPILImage(), transforms.RandomResizedCrop(224,scale=(0.90,1.0),ratio=(0.95,1.05)), transforms.RandomRotation(15), transforms.ColorJitter(brightness=.10,contrast=.10,saturation=.03), transforms.ToTensor(), transforms.Normalize(EfficientNet_B0_Weights.DEFAULT.transforms().mean, EfficientNet_B0_Weights.DEFAULT.transforms().std)])
    val_tf=transforms.Compose([transforms.ToPILImage(),transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize(EfficientNet_B0_Weights.DEFAULT.transforms().mean, EfficientNet_B0_Weights.DEFAULT.transforms().std)])
    tl=DataLoader(DRDataset(train,train_tf),batch_size=BATCH,shuffle=True,num_workers=0); vl=DataLoader(DRDataset(val,val_tf),batch_size=BATCH,shuffle=False,num_workers=0)
    counts=train.diagnosis.value_counts().reindex(range(5)).to_numpy(); weights=torch.tensor(len(train)/(5*counts),dtype=torch.float32,device=dev); loss=nn.CrossEntropyLoss(weights)
    model=efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT); n=model.classifier[1].in_features; model.classifier=nn.Sequential(nn.Dropout(.2),nn.Linear(n,5)); model.to(dev)
    for p in model.features.parameters(): p.requires_grad=False
    hist=[]; best=-1.; best_epoch=0; stale=0
    def train_epoch(opt):
        model.train(); total=correct=nobs=0
        for x,y in tl:
            x,y=x.to(dev),y.to(dev); opt.zero_grad(); o=model(x); z=loss(o,y); z.backward(); opt.step()
            total+=z.item()*len(y); correct+=(o.argmax(1)==y).sum().item(); nobs+=len(y)
        return total/nobs,correct/nobs
    # Stage 1: head only.
    opt=torch.optim.AdamW(model.classifier.parameters(),lr=3e-4,weight_decay=1e-4)
    # Stage 2 sets distinct backbone/head learning rates and uses plateau scheduling.
    for epoch in range(1,MAX_EPOCHS+1):
        if epoch==WARMUP_EPOCHS+1:
            for p in model.features[5:].parameters(): p.requires_grad=True
            opt=torch.optim.AdamW([{"params":model.features[5:].parameters(),"lr":2e-5},{"params":model.classifier.parameters(),"lr":2e-4}],weight_decay=1e-4)
            scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",factor=.5,patience=2,min_lr=1e-6)
        trloss,tracc=train_epoch(opt); vloss,y,p,q=evaluate(model,vl,loss,dev); m,*_=metrics(y,p)
        hist.append({"epoch":epoch,"train_loss":trloss,"train_accuracy":tracc,"val_loss":vloss,"val_accuracy":m["Accuracy"],"val_macro_f1":m["Macro_F1"],"val_macro_recall":m["Macro_Recall_Sensitivity"],"severe_recall":m["Severe_DR_Recall"],"proliferative_recall":m["Proliferative_DR_Recall"]})
        print(f"Epoch {epoch:02d}/{MAX_EPOCHS} | train loss {trloss:.4f} | val loss {vloss:.4f} | val Macro F1 {m['Macro_F1']:.4f} | Macro Recall {m['Macro_Recall_Sensitivity']:.4f} | Severe Recall {m['Severe_DR_Recall']:.4f} | Proliferative Recall {m['Proliferative_DR_Recall']:.4f}", flush=True)
        if epoch>WARMUP_EPOCHS: scheduler.step(m["Macro_F1"])
        if m["Macro_F1"]>best:
            best=m["Macro_F1"]; best_epoch=epoch; stale=0; torch.save(model.state_dict(),MODEL_PATH)
        elif epoch>WARMUP_EPOCHS:
            stale+=1
            if stale>=PATIENCE: break
    pd.DataFrame(hist).to_csv(OUT/"training_log.csv",index=False)
    model.load_state_dict(torch.load(MODEL_PATH,map_location=dev,weights_only=True)); vloss,y,p,q=evaluate(model,vl,loss,dev); g,pc,rc,fc,sup,sp,cm=metrics(y,p)
    pd.DataFrame([{**g,"Validation_Loss":vloss,"Experiment":"A_weighted_cross_entropy"}]).to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame({"Class":range(5),"Description":CLASSES,"Support":sup,"Precision":pc,"Recall_Sensitivity":rc,"F1_Score":fc,"Specificity":sp}).to_csv(OUT/"class_metrics.csv",index=False)
    pred=val.copy(); pred["predicted_diagnosis"]=p
    for i in range(5): pred[f"prob_class_{i}"]=q[:,i]
    pred.to_csv(OUT/"validation_predictions.csv",index=False)
    err=pred[pred.diagnosis!=pred.predicted_diagnosis].copy(); err["error_type"]=np.select([(err.diagnosis==0)&(err.predicted_diagnosis>0),(err.diagnosis>0)&(err.predicted_diagnosis==0),(err.diagnosis.eq(1)&err.predicted_diagnosis.eq(2))|(err.diagnosis.eq(2)&err.predicted_diagnosis.eq(1)),(err.diagnosis.eq(2)&err.predicted_diagnosis.eq(3))|(err.diagnosis.eq(3)&err.predicted_diagnosis.eq(2)),(err.diagnosis.eq(3)&err.predicted_diagnosis.eq(4))|(err.diagnosis.eq(4)&err.predicted_diagnosis.eq(3)),err.diagnosis.isin([3,4])&(err.predicted_diagnosis<err.diagnosis)], ["No DR -> DR","DR -> No DR","Mild <-> Moderate","Moderate <-> Severe","Severe <-> Proliferative","Severe/Proliferative -> lower severity"],default="Other")
    err.to_csv(OUT/"error_analysis.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,6)); sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=CLASSES,yticklabels=CLASSES,ax=ax); ax.set(xlabel="Predicted",ylabel="True",title="M2.1 Experiment A confusion matrix"); fig.tight_layout(); fig.savefig(OUT/"confusion_matrix.png",dpi=300); plt.close(fig)
    h=pd.DataFrame(hist); fig,ax=plt.subplots(1,2,figsize=(13,4)); ax[0].plot(h.epoch,h.train_loss,label="train");ax[0].plot(h.epoch,h.val_loss,label="validation");ax[0].legend();ax[0].set(title="Loss",xlabel="Epoch"); ax[1].plot(h.epoch,h.val_macro_f1,label="Macro F1");ax[1].plot(h.epoch,h.val_macro_recall,label="Macro Recall");ax[1].legend();ax[1].set(title="Validation metrics",xlabel="Epoch"); fig.tight_layout();fig.savefig(OUT/"training_curves.png",dpi=300);plt.close(fig)
    base=pd.read_csv(M2/"metrics.csv").iloc[0]; rows=[]; mapping=[("Accuracy","Accuracy"),("Macro Precision","Macro_Precision"),("Macro Recall","Macro_Recall_Sensitivity"),("Macro F1","Macro_F1"),("Weighted F1","Weighted_F1"),("Macro Specificity","Macro_Specificity"),("No DR Recall",None),("Mild Recall",None),("Moderate Recall",None),("Severe Recall","Severe_DR_Recall"),("Proliferative Recall","Proliferative_DR_Recall")]; bc=pd.read_csv(M2/"class_metrics.csv")
    for label,key in mapping:
        if key: a,b=base[key],g[key]
        else: i=["No DR Recall","Mild Recall","Moderate Recall"].index(label);a=bc.iloc[i].Recall_Sensitivity;b=rc[i]
        rows.append({"Metric":label,"M2 Baseline":a,"M2.1":b,"Change":b-a})
    pd.DataFrame(rows).to_csv(OUT/"m2_vs_m21_comparison.csv",index=False)
    with open(OUT/"training_summary.txt","w",encoding="utf8") as f: f.write(f"M2.1 Experiment A\nDevice: {dev}\nPython: {platform.python_version()}\nPyTorch: {torch.__version__}\ntorchvision: {torchvision.__version__}\nSeed: 42\nSplit: 2827/707 (reused)\nBatch size: {BATCH}\nLoss: weighted CrossEntropy, weights={weights.cpu().tolist()}\nOptimizer: AdamW, head LR=3e-4 then 2e-4; upper backbone LR=2e-5; WD=1e-4\nScheduler: ReduceLROnPlateau\nAugmentation: crop 0.90-1.00, rotation +/-15, brightness/contrast 0.10, saturation 0.03; no flip\nBest epoch: {best_epoch}; Best Macro F1: {g['Macro_F1']:.6f}\nHigh-risk lower-grade false negatives: {int(((err.diagnosis.isin([3,4]))&(err.predicted_diagnosis<err.diagnosis)).sum())}\n")
    # Final checkpoint/probability verification.
    with torch.no_grad(): assert model(torch.zeros(1,3,224,224,device=dev)).shape==(1,5); assert torch.allclose(model(torch.zeros(1,3,224,224,device=dev)).softmax(1).sum(1),torch.ones(1,device=dev),atol=1e-5)
if __name__=="__main__": main()
