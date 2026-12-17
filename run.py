"""Start the local model and Streamlit together. Ctrl+C stops both."""

import os
from pathlib import Path
import subprocess
import sys
import time

import httpx

from agents import MODEL, PORT, URL


def main():
    os.chdir(Path(__file__).parent)
    server = subprocess.Popen([
        "runtime/llama-server.exe",
        "--model", f"models/{MODEL}.gguf", "--alias", MODEL,
        "--host", "127.0.0.1", "--port", str(PORT), "--no-ui",
        "--threads", "12", "--parallel", "1", "--ctx-size", "4096",
    ])
    try:
        with httpx.Client(trust_env=False) as client:
            for _ in range(90):
                if server.poll() is not None:
                    raise RuntimeError("llama-server exited during startup")
                try:
                    if client.get(URL + "/health").is_success:
                        break
                except httpx.ConnectError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Qwen did not start")
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.address", "127.0.0.1", "--browser.gatherUsageStats", "false",
        ], check=True)
    finally:
        server.terminate()
        server.wait()


if __name__ == "__main__":
    main()
