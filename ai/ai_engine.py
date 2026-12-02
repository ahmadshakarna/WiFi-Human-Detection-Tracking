from __future__ import annotations
from pathlib import Path
import numpy as np

WINDOW, FEATURES = 32, 12
LABELS = {0: "absent", 1: "stationary", 2: "moving"}

def vector_from_update(msg: dict) -> np.ndarray:
    f, c, nodes = msg.get("features") or {}, msg.get("classification") or {}, msg.get("nodes") or []
    vals = [f.get("mean_rssi",0), f.get("variance",0), f.get("motion_band_power",0),
      f.get("breathing_band_power",0), f.get("dominant_freq_hz",0), f.get("change_points",0),
      f.get("spectral_power",0), float(bool(c.get("presence",False))), c.get("confidence",0),
      len(nodes), float(np.mean([n.get("rssi_dbm",0) for n in nodes])) if nodes else 0,
      float(np.mean([n.get("subcarrier_count",0) for n in nodes])) if nodes else 0]
    return np.nan_to_num(np.asarray(vals,dtype=np.float32),nan=0,posinf=0,neginf=0)

class AIEngine:
    def __init__(self, model_path="models/cnn_lstm.pt"):
        self.history=[]; self.model=None; self.mean=None; self.std=None
        p=Path(model_path)
        norm=p.with_suffix(".norm.npz")
        if p.exists():
            try:
                import torch
                from train import CNNLSTM
                self.model=CNNLSTM(FEATURES,3)
                self.model.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
                self.model.eval()
                if norm.exists():
                    stats=np.load(norm); self.mean=stats["mean"]; self.std=stats["std"]
            except Exception as e: print("Model unavailable; using CSI feature baseline:",e)
    def predict(self,msg):
        self.history=(self.history+[vector_from_update(msg)])[-WINDOW:]
        c=msg.get("classification") or {}
        out={"status":"warming_up" if len(self.history)<WINDOW else "ready",
          "motion":c.get("motion_level","unknown"),"presence":bool(c.get("presence",False)),
          "confidence":float(c.get("confidence",0)),"person_count":msg.get("estimated_persons"),
          "ai_model":"cnn_lstm" if self.model is not None else "csi_feature_baseline"}
        if self.model is not None and len(self.history)==WINDOW:
            import torch
            seq=np.stack(self.history)[None]
            if self.mean is not None and self.std is not None: seq=(seq-self.mean)/self.std
            with torch.no_grad():
                probs=torch.softmax(self.model(torch.tensor(seq,dtype=torch.float32)),dim=-1)[0]
            idx=int(torch.argmax(probs))
            out.update(motion=LABELS[idx],ai_confidence=float(probs[idx]))
        return out
