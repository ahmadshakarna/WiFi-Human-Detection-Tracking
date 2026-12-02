"""Train on labelled feature CSV. Columns: 12 features, then label (0 absent, 1 stationary, 2 moving)."""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
FEATURES,WINDOW=12,32
class CNNLSTM(nn.Module):
    def __init__(self,features=FEATURES,classes=3):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(features,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,64,3,padding=1),nn.ReLU())
        self.lstm=nn.LSTM(64,48,batch_first=True)
        self.head=nn.Sequential(nn.Linear(48,32),nn.ReLU(),nn.Dropout(.2),nn.Linear(32,classes))
    def forward(self,x):
        x=self.conv(x.transpose(1,2)).transpose(1,2)
        _,(h,_)=self.lstm(x)
        return self.head(h[-1])
def main():
    p=argparse.ArgumentParser();p.add_argument("csv");p.add_argument("--epochs",type=int,default=30);p.add_argument("--out",default="models/cnn_lstm.pt");a=p.parse_args()
    d=np.genfromtxt(a.csv,delimiter=",",names=True,dtype=np.float32,encoding="utf8")
    names=d.dtype.names
    if not names or "label" not in names: raise SystemExit("CSV must have feature columns and label")
    cols=[n for n in names if n!="label"]
    if len(cols)!=FEATURES: raise SystemExit(f"Expected {FEATURES} feature columns, got {len(cols)}")
    x=np.column_stack([d[n] for n in cols]).astype(np.float32);y=np.asarray(d["label"],dtype=np.int64)
    if len(x)<WINDOW: raise SystemExit("Need at least 32 labelled rows")
    xs=np.stack([x[i-WINDOW+1:i+1] for i in range(WINDOW-1,len(x))]);ys=y[WINDOW-1:]
    mean=xs.reshape(-1,FEATURES).mean(0);std=xs.reshape(-1,FEATURES).std(0)+1e-6;xs=(xs-mean)/std
    loader=DataLoader(TensorDataset(torch.tensor(xs),torch.tensor(ys)),batch_size=32,shuffle=True)
    model=CNNLSTM();opt=torch.optim.Adam(model.parameters(),lr=1e-3);lossfn=nn.CrossEntropyLoss()
    for ep in range(a.epochs):
        model.train();total=0
        for bx,by in loader:
            opt.zero_grad();loss=lossfn(model(bx),by);loss.backward();opt.step();total+=loss.item()
        print(f"epoch {ep+1}/{a.epochs} loss={total/len(loader):.4f}")
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),a.out)
    np.savez(Path(a.out).with_suffix(".norm.npz"),mean=mean,std=std);print("Saved",a.out)
if __name__=="__main__": main()
