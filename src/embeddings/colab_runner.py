"""Wrapper around the Colab CLI for reproducible remote GPU execution.

Design guarantees:
- Enforces ASCII-only remote scripts on Windows (prevents cp1252 decode errors).
- Inspects remote stdout/stderr for Python tracebacks (since ``colab exec`` may
  exit with status 0 even when remote Python raises an exception).
- Always stops the Colab GPU session in ``finally`` blocks for high-level jobs
  so no idle T4 runtime burns compute units.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Union

logger = logging.getLogger(__name__)

DEFAULT_COLAB_BINARY = r"C:\Users\ttt\.local\bin\colab.exe"
_TRACEBACK_MARKERS = (
    "Traceback (most recent call last):",
    "SyntaxError:",
    "ModuleNotFoundError:",
    "RuntimeError:",
)


@dataclass(frozen=True)
class ColabJobResult:
    """Outcome of a single Colab CLI command or remote script execution."""

    command: List[str]
    returncode: int
    stdout: str
    stderr: str

    @property
    def has_remote_error(self) -> bool:
        combined = f"{self.stdout}\n{self.stderr}"
        return self.returncode != 0 or any(marker in combined for marker in _TRACEBACK_MARKERS)


def validate_ascii_script(script_path: Union[str, Path]) -> None:
    """Ensure a Python script sent via ``colab exec -f`` is strictly ASCII."""
    path = Path(script_path)
    if not path.exists():
        raise FileNotFoundError(f"Remote script not found: {path}")
    raw = path.read_bytes()
    try:
        raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Remote Colab script {path} must be strictly ASCII-only "
            f"(non-ASCII byte at offset {exc.start})"
        ) from exc


class ColabRunner:
    """Clean programmatic interface over the local ``colab`` CLI."""

    def __init__(
        self,
        colab_bin: Optional[str] = None,
        command_runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
    ) -> None:
        if colab_bin:
            self.colab_bin = colab_bin
        elif Path(DEFAULT_COLAB_BINARY).exists():
            self.colab_bin = DEFAULT_COLAB_BINARY
        else:
            self.colab_bin = shutil.which("colab") or "colab"
        self._runner = command_runner or subprocess.run

    def _run(self, args: Sequence[str], timeout: Optional[int] = None) -> ColabJobResult:
        cmd = [self.colab_bin, *args]
        logger.info("Executing Colab CLI: %s", " ".join(cmd))
        proc = self._runner(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return ColabJobResult(
            command=cmd,
            returncode=int(proc.returncode),
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
        )

    def create_session(self, session_name: str, gpu: str = "T4") -> ColabJobResult:
        res = self._run(["new", "-s", session_name, "--gpu", gpu])
        if res.returncode != 0:
            raise RuntimeError(f"Failed to create Colab session {session_name}: {res.stderr or res.stdout}")
        return res

    def install_packages(self, session_name: str, packages: Sequence[str]) -> ColabJobResult:
        if not packages:
            return ColabJobResult(command=[], returncode=0, stdout="", stderr="")
        res = self._run(["install", "-s", session_name, *packages])
        if res.returncode != 0:
            raise RuntimeError(f"Failed to install packages on {session_name}: {res.stderr or res.stdout}")
        return res

    def upload_file(
        self,
        session_name: str,
        local_path: Union[str, Path],
        remote_path: str,
    ) -> ColabJobResult:
        src = Path(local_path)
        if not src.exists():
            raise FileNotFoundError(f"Local upload file not found: {src}")
        res = self._run(["upload", "-s", session_name, str(src), remote_path])
        if res.returncode != 0:
            raise RuntimeError(f"Upload failed ({src} -> {remote_path}): {res.stderr or res.stdout}")
        return res

    def exec_script(
        self,
        session_name: str,
        script_path: Union[str, Path],
        timeout: int = 300,
    ) -> ColabJobResult:
        validate_ascii_script(script_path)
        res = self._run(
            ["exec", "-s", session_name, "-f", str(script_path), "--timeout", str(timeout)],
            timeout=timeout + 60,
        )
        if res.has_remote_error:
            raise RuntimeError(
                f"Remote Colab script failed ({script_path}):\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        return res

    def download_file(
        self,
        session_name: str,
        remote_path: str,
        local_path: Union[str, Path],
    ) -> ColabJobResult:
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        res = self._run(["download", "-s", session_name, remote_path, str(dst)])
        if res.returncode != 0:
            raise RuntimeError(f"Download failed ({remote_path} -> {dst}): {res.stderr or res.stdout}")
        return res

    def stop_session(self, session_name: str) -> ColabJobResult:
        return self._run(["stop", "-s", session_name])

    def run_embedding_job(
        self,
        session_name: str = "cse445-ml",
        gpu: str = "T4",
        posts_csv: Union[str, Path] = "data/posts.csv",
        script_path: Union[str, Path] = "scripts/colab_embed_posts.py",
        output_npz: Union[str, Path] = "artifacts/posts_embeddings.npz",
        output_summary: Union[str, Path] = "artifacts/embed_summary.json",
        packages: Sequence[str] = ("sentence-transformers",),
        timeout: int = 300,
    ) -> ColabJobResult:
        """End-to-end SBERT embedding job on Colab GPU with guaranteed cleanup."""
        validate_ascii_script(script_path)
        self.create_session(session_name=session_name, gpu=gpu)
        try:
            self.install_packages(session_name=session_name, packages=packages)
            self.upload_file(session_name, posts_csv, "/content/posts.csv")
            exec_result = self.exec_script(session_name, script_path, timeout=timeout)
            self.download_file(session_name, "/content/posts_embeddings.npz", output_npz)
            self.download_file(session_name, "/content/embed_summary.json", output_summary)
            return exec_result
        finally:
            stop_res = self.stop_session(session_name)
            if stop_res.returncode != 0:
                logger.warning("Failed to stop Colab session %s: %s", session_name, stop_res.stderr)

    def run_keybert_job(
        self,
        session_name: str = "cse445-ml",
        gpu: str = "T4",
        posts_csv: Union[str, Path] = "data/posts.csv",
        topic_assignments_json: Union[str, Path] = "artifacts/topic_assignments.json",
        embeddings_npz: Optional[Union[str, Path]] = "artifacts/posts_embeddings.npz",
        script_path: Union[str, Path] = "scripts/colab_keybert.py",
        output_json: Union[str, Path] = "artifacts/topic_keywords.json",
        packages: Sequence[str] = ("sentence-transformers", "keybert"),
        timeout: int = 300,
    ) -> ColabJobResult:
        """End-to-end KeyBERT extraction job on Colab GPU with guaranteed cleanup."""
        validate_ascii_script(script_path)
        self.create_session(session_name=session_name, gpu=gpu)
        try:
            self.install_packages(session_name=session_name, packages=packages)
            self.upload_file(session_name, posts_csv, "/content/posts.csv")
            self.upload_file(session_name, topic_assignments_json, "/content/topic_assignments.json")
            if embeddings_npz and Path(embeddings_npz).exists():
                self.upload_file(session_name, embeddings_npz, "/content/posts_embeddings.npz")
            exec_result = self.exec_script(session_name, script_path, timeout=timeout)
            self.download_file(session_name, "/content/topic_keywords.json", output_json)
            return exec_result
        finally:
            stop_res = self.stop_session(session_name)
            if stop_res.returncode != 0:
                logger.warning("Failed to stop Colab session %s: %s", session_name, stop_res.stderr)
