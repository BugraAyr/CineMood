"""Start CineMood:  python run.py   →  http://127.0.0.1:8000
   python run.py --open   also opens the browser once the server is ready
   (if CineMood is already running, --open just opens the browser)."""
import os
import socket
import sys
import threading
import time
import webbrowser

import uvicorn


def _port_open(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _open_when_ready(url, port):
    for _ in range(240):                      # up to ~2 minutes for the first start
        if _port_open(port):
            webbrowser.open(url)
            return
        time.sleep(0.5)


if __name__ == "__main__":
    root = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, root)
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(root, ".env"))
    except ImportError:
        pass
    host = os.getenv("HOST", "127.0.0.1")   # use HOST=0.0.0.0 to open it from your phone on the same Wi-Fi
    port = int(os.getenv("PORT", 8000))
    url = f"http://127.0.0.1:{port}"
    if "--open" in sys.argv:
        if _port_open(port):                  # already running -> just show it
            webbrowser.open(url)
            sys.exit(0)
        threading.Thread(target=_open_when_ready, args=(url, port), daemon=True).start()
    uvicorn.run("backend.main:app", host=host, port=port, reload=False)
