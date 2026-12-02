# WiFiSense AI - Windows standalone build

## For the developer (one-time build)
1. Install Python 3.12 or 3.13 on the development PC.
2. Open this folder in File Explorer.
3. Double-click `build_windows.bat`.
4. When it finishes, the executable is at `dist/WiFiSenseAI.exe`.

Python and pip are used only to build the executable. They are not required on the target PC.

## For the user / demo PC
1. Copy `WiFiSenseAI.exe` to the Windows PC.
2. Connect the PC and ESP32 nodes to the same local network.
3. Double-click `WiFiSenseAI.exe`.
4. The dashboard opens automatically in the browser.

The ESP32 firmware must already be configured to send its CSI UDP datagrams to the LAN broadcast address on UDP port 5005. No reflashing is required when moving the application to another PC on the same LAN.

## Notes
- UDP port 5005 must be available. If another receiver already owns it, close that receiver and restart WiFiSense AI.
- The app currently uses the CSI feature baseline unless a compatible trained model is placed at `models/cnn_lstm.pt`.
- The current parser expects the project's CSI packet format and is not a universal ESP32 CSI parser.
- Multi-person counting and spatial tracking are not yet validated; do not treat the current 0/1 presence estimate as accurate multi-person tracking.


The repository also builds this executable automatically through GitHub Actions whenever files under `ai/` change. The generated `WiFiSenseAI-Windows` artifact is attached to the workflow run.
