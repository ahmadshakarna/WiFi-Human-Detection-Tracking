# WiFiSense AI

Independent application. It consumes the existing RuView sensing WebSocket and does not modify RuView or its firmware. It uses the documented sensing_update fields: features, classification, nodes and estimated_persons.

## Run on Windows PowerShell

Keep your existing RuView sensing server running (WebSocket default: ws://127.0.0.1:8765/ws/sensing). In PowerShell:

~~~powershell
cd ai
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:RUVIEW_WS="ws://127.0.0.1:8765/ws/sensing"
uvicorn main:app --host 0.0.0.0 --port 8000
~~~

Open http://127.0.0.1:8000. This dashboard is independent and uses port 8000.

## CNN-LSTM training

The live bridge immediately forwards measured RuView presence, motion, confidence and person count. The CNN-LSTM is activated only after it has been trained on labelled samples; no random/untrained model is presented as an AI result.

Create a CSV with exactly these 12 feature columns followed by label:
mean_rssi,variance,motion_band_power,breathing_band_power,dominant_freq_hz,change_points,spectral_power,presence,confidence,node_count,mean_node_rssi,mean_subcarrier_count,label

Labels: 0=absent, 1=stationary, 2=moving. Rows must be consecutive time samples. Train with:

~~~powershell
python train.py labelled_features.csv --epochs 30
~~~

The trained weights are saved to models/cnn_lstm.pt. Person count remains the upstream measured estimate until a separately labelled multi-person dataset is collected and validated.

Important: the old raw UDP hex capture is not a parsed CSI training dataset. This app intentionally consumes RuView's already-decoded sensing stream rather than re-parsing binary packets.
