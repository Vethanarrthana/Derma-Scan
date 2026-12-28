"""Run on a GPU (e.g. Google Colab): python train.py /path/to/dataset
dataset/<class name>/*.jpg  (include a 'Normal' folder)"""
import json, sys, copy
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms as T
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score

def main():
    norm = T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    aug = T.Compose([T.RandomResizedCrop(224,(0.7,1)), T.RandomHorizontalFlip(), T.RandomRotation(20),
                     T.ColorJitter(0.2,0.2,0.2), T.ToTensor(), norm])
    plain = T.Compose([T.Resize((224,224)), T.ToTensor(), norm])
    a, b = datasets.ImageFolder(sys.argv[1], aug), datasets.ImageFolder(sys.argv[1], plain)
    y = np.array(a.targets)
    tr, rest = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
    va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=42)
    dl = lambda d,i,s=False: DataLoader(Subset(d,i), 32, shuffle=s, num_workers=2)
    train, val, test = dl(a,tr,True), dl(b,va), dl(b,te)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = models.efficientnet_b0(weights="DEFAULT")
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(a.classes))
    m.to(dev)
    counts = np.bincount(y[tr], minlength=len(a.classes))
    w = torch.tensor(np.sqrt(counts.mean()/counts), dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 25)
    def evaluate(loader):
        m.eval(); t, p = [], []
        with torch.no_grad():
            for x, l in loader:
                p += m(x.to(dev)).argmax(1).cpu().tolist(); t += l.tolist()
        return t, p
    best, state = 0, None
    for e in range(25):
        m.train()
        for x, l in train:
            opt.zero_grad(); loss_fn(m(x.to(dev)), l.to(dev)).backward(); opt.step()
        sch.step()
        score = f1_score(*evaluate(val), average="macro")
        print(f"epoch {e+1}: val macro-F1 {score:.3f}")
        if score >= best: best, state = score, copy.deepcopy(m.state_dict())
    m.load_state_dict(state)
    print(classification_report(*evaluate(test), target_names=a.classes, zero_division=0))
    out = Path(__file__).parent/"model"; out.mkdir(exist_ok=True)
    m.cpu().eval()
    torch.onnx.export(m, torch.randn(1,3,224,224), out/"model.onnx", input_names=["x"], dynamo=False)
    (out/"labels.json").write_text(json.dumps(a.classes))

if __name__ == "__main__":
    main()
