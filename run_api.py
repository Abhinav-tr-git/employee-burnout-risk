"""
run_api.py

Convenience script to start the FastAPI server.
This avoids typing long uvicorn commands.
"""

import os

if __name__ == "__main__":
    os.system("uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload")
