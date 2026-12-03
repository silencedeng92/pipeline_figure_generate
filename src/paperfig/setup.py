"""Provision pinned upstream checkouts and their isolated Python environments."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


UPSTREAMS = {
    "paperbanana": (
        "PaperBanana", "https://github.com/dwzhu-pku/PaperBanana.git",
        "9ceea039be86dd40294361856a4b7bf097d9e2b7",
    ),
    "autofigure": (
        "AutoFigure-Edit", "https://github.com/ResearAI/AutoFigure-Edit.git",
        "9382aad466eb367aea6dc1c7108ece8c1920cf53",
    ),
}


def venv_python(repo: Path) -> Path:
    executable = Path("Scripts/python.exe") if os.name == "nt" else Path("bin/python")
    return repo / ".venv" / executable


def _ensure_checkout(vendor: Path, name: str, url: str, revision: str, git: str) -> Path:
    checkout = vendor / name
    if not checkout.exists():
        subprocess.run(
            [git, "clone", "--filter=blob:none", "--no-checkout", url, str(checkout)],
            check=True, cwd=vendor,
        )
        subprocess.run([git, "checkout", "--detach", revision], check=True, cwd=checkout)
    if not (checkout / ".git").exists():
        raise ValueError(f"Expected an upstream Git checkout at {checkout}")
    head = subprocess.check_output([git, "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if head != revision:
        raise ValueError(f"{checkout} must be at {revision}; found {head}. Use a checkout at the pinned revision.")
    return checkout


def setup_upstreams(root: Path, stage: str = "all") -> None:
    git, uv = shutil.which("git"), shutil.which("uv")
    if not git or not uv:
        raise RuntimeError("setup requires git and uv on PATH")
    vendor = root / "vendor"
    vendor.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.setdefault("UV_CACHE_DIR", str(root / ".uv-cache"))
    env.setdefault("UV_PYTHON_INSTALL_DIR", str(root / ".uv-python"))
    env.setdefault("HF_HOME", str(vendor / ".hf-home"))
    env.setdefault("HF_HUB_CACHE", str(vendor / ".hf-cache"))
    python_version = sys.executable if sys.version_info[:2] == (3, 12) else "3.12"
    selection = UPSTREAMS if stage == "all" else (stage,)
    for key in selection:
        checkout = _ensure_checkout(vendor, *UPSTREAMS[key], git)
        python = venv_python(checkout)
        if not python.is_file():
            subprocess.run(
                [uv, "venv", "--python", python_version, str(checkout / ".venv")],
                check=True, env=env, cwd=checkout,
            )
        install = [uv, "pip", "install", "--python", str(python), "-r", "requirements.txt"]
        if key == "autofigure":
            install.extend(["--torch-backend", "cpu"])
        subprocess.run(install, check=True, env=env, cwd=checkout)

        if key == "paperbanana":
            diagram = checkout / "data" / "PaperBananaBench" / "diagram"
            if any(not (diagram / f"{split}.json").is_file() for split in ("test", "ref")):
                subprocess.run(
                    [str(python), "scripts/prepare_bench.py", "--tasks", "diagram"],
                    check=True, env=env, cwd=checkout,
                )
        print(f"Ready: {checkout}")
