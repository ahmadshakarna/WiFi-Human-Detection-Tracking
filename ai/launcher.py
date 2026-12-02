from __future__ import annotations

import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path
from tkinter import Tk, messagebox

import uvicorn


def app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def popup(title: str, message: str) -> None:
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    messagebox.showerror(title, message, parent=root)
    root.destroy()


def check_udp_port() -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("0.0.0.0", int(os.getenv("WIFISENSE_UDP_PORT", "5005"))))
        return True
    except OSError:
        popup(
            "WiFiSense AI - Port in use",
            "UDP port 5005 is already being used by another program.\n\n"
            "Close the other CSI receiver, then open WiFiSense AI again.",
        )
        return False
    finally:
        sock.close()


def open_browser() -> None:
    time.sleep(2.0)
    webbrowser.open("http://127.0.0.1:8000")


def main() -> None:
    os.chdir(app_root())
    if not check_udp_port():
        return

    threading.Thread(target=open_browser, daemon=True).start()
    config = uvicorn.Config(
        "main:app",
        host="127.0.0.1",
        port=8000,
        log_level="warning",
        access_log=False,
    )
    try:
        uvicorn.Server(config).run()
    except Exception as exc:
        popup("WiFiSense AI", f"Could not start the application.\n\n{exc}")


if __name__ == "__main__":
    main()
