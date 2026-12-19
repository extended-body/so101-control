"""Running llama-server with the hand model (hand boxes plus open/closed state), downloaded from
Hugging Face on first use."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import ContextManager, Iterator

from huggingface_hub import hf_hub_download

MODEL_REPO = "extended-body/LFM2.5-VL-450M-Hand-Analysis"
MODEL_FILE = "LFM2.5-VL-450M-Hand-Analysis-Q8_0.gguf"
PROJECTOR_FILE = "mmproj-LFM2.5-VL-450M-Hand-Analysis-F16.gguf"
SERVER_HOST = "127.0.0.1"
CONTEXT_TOKENS = 4096
READY_TIMEOUT_S = 120.0
READY_POLL_S = 0.25
HEALTH_TIMEOUT_S = 1.0
SHUTDOWN_TIMEOUT_S = 10.0
LOG_PATH = Path(tempfile.gettempdir()) / "so101-hand-tracking-llama-server.log"


def existingLlamaServer(server_url: str) -> ContextManager[str]:
    if not isHealthy(server_url):
        raise ConnectionError(f"No ready llama-server answers at {server_url}")
    return nullcontext(server_url)


@contextmanager
def runningLlamaServer(port: int) -> Iterator[str]:
    """Start llama-server on this machine, yield its URL once the model is loaded, stop it on exit."""
    server_url = f"http://{SERVER_HOST}:{port}"
    command = serverCommand(*downloadModel(), port)
    print(f"Starting llama-server with {MODEL_REPO} on {server_url} (log: {LOG_PATH})")
    with LOG_PATH.open("w") as log, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as server:
        try:
            waitUntilReady(server_url, server)
            yield server_url
        finally:
            stopServer(server)


def downloadModel() -> tuple[str, str]:
    """The local paths of the model and projector files, fetched into the Hugging Face cache once."""
    return hf_hub_download(MODEL_REPO, MODEL_FILE), hf_hub_download(MODEL_REPO, PROJECTOR_FILE)


def serverCommand(model_path: str, projector_path: str, port: int) -> list[str]:
    executable = shutil.which("llama-server")
    if executable is None:
        raise FileNotFoundError("llama-server not found. Install llama.cpp first: brew install llama.cpp")
    return [
        executable,
        "--model", model_path,
        "--mmproj", projector_path,
        "--host", SERVER_HOST,
        "--port", str(port),
        "--ctx-size", str(CONTEXT_TOKENS),
        "--parallel", "1",
    ]


def waitUntilReady(server_url: str, server: subprocess.Popen) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_S
    while not isHealthy(server_url):
        if server.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {server.returncode}; see {LOG_PATH}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"llama-server was not ready after {READY_TIMEOUT_S:.0f} s; see {LOG_PATH}")
        time.sleep(READY_POLL_S)


def isHealthy(server_url: str) -> bool:
    """llama-server answers /health with 503 while loading the model and 200 once it can serve."""
    try:
        with urllib.request.urlopen(f"{server_url}/health", timeout=HEALTH_TIMEOUT_S) as response:
            return response.status == 200
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return False


def stopServer(server: subprocess.Popen) -> None:
    server.terminate()
    try:
        server.wait(timeout=SHUTDOWN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        server.kill()
