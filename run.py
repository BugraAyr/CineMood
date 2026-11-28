"""Start CineMood:  python run.py   →  http://127.0.0.1:8000"""
import os
import sys

import uvicorn

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    host = os.getenv("HOST", "127.0.0.1")   # use HOST=0.0.0.0 to open it from your phone on the same Wi-Fi
    uvicorn.run("backend.main:app", host=host, port=int(os.getenv("PORT", 8000)), reload=False)
