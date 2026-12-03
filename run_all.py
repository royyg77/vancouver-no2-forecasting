"""Redo the whole project in one command: machine info, build, tests, then the notebooks.

    python run_all.py

Steps, in order (it stops at the first failure):
    1. machine and versions -> printed and saved to results/run_info.txt
    2. python build.py, then python build.py graph
    3. pytest tests -q
    4. notebooks/02_lightgbm.ipynb, then notebooks/03_gnn.ipynb, executed in place and saved with
       their outputs; this includes their final sections, which score 2024
    5. summary: the files in results/ and the time each step took
"""

import datetime
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
NOTEBOOKS = ["notebooks/02_lightgbm.ipynb", "notebooks/03_gnn.ipynb"] # run in this order
PACKAGES = ["pandas", "numpy", "pyarrow", "lightgbm", "torch", "scikit-learn", "nbclient"]


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}", flush=True)


def git(*args: str) -> str:
    """Output of a git command in the repo, or "" if git is missing or fails."""
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def cpu_name() -> str:
    if sys.platform == "darwin":
        name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    elif Path("/proc/cpuinfo").exists():
        lines = [l for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")]
        name = lines[0].split(":", 1)[1].strip() if lines else ""
    else:
        name = platform.processor()
    return f"{name or platform.machine()}, {os.cpu_count()} cores"


def gpu_name() -> str:
    try:
        import torch
    except ImportError:
        return "unknown (torch not installed)"
    if torch.cuda.is_available():
        return f"cuda: {torch.cuda.get_device_name(0)}"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu only"


def machine_info() -> None:
    """Print the machine and package versions, and save them to results/run_info.txt."""
    commit = git("rev-parse", "HEAD") or "unknown"
    if git("status", "--porcelain"):
        commit += " (uncommitted changes)"
    lines = [
        f"date: {datetime.datetime.now().astimezone():%Y-%m-%d %H:%M %Z}",
        f"git commit: {commit}",
        f"python: {platform.python_version()} ({sys.executable})",
        f"os: {platform.platform()}",
        f"cpu: {cpu_name()}",
        f"gpu: {gpu_name()}",
    ]
    for name in PACKAGES:
        try:
            lines.append(f"{name}: {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{name}: not installed")
    print("\n".join(lines))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "run_info.txt").write_text("\n".join(lines) + "\n")


def run(*args: str) -> None:
    """Run a command with this same Python, from the repo root; stop the run if it fails."""
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def kernel_manager(spec_dir: str):
    """A Jupyter kernel that runs this same Python, whatever kernels are installed on the machine."""
    from jupyter_client.kernelspec import KernelSpecManager
    from jupyter_client.manager import KernelManager

    kernel = Path(spec_dir) / "run_all"
    kernel.mkdir(exist_ok=True)
    spec = {"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "run_all", "language": "python"}
    (kernel / "kernel.json").write_text(json.dumps(spec))
    return KernelManager(kernel_name="run_all", kernel_spec_manager=KernelSpecManager(kernel_dirs=[spec_dir]))


def run_notebooks() -> None:
    """Execute each notebook in place with no cell time limit; save it even if a cell fails."""
    import nbformat
    from nbclient import NotebookClient

    for rel in NOTEBOOKS:
        path = ROOT / rel
        print(f"\n{rel} ...", flush=True)
        start = time.perf_counter()
        nb = nbformat.read(path, as_version=4)
        with tempfile.TemporaryDirectory() as spec_dir:
            km = kernel_manager(spec_dir)
            client = NotebookClient(nb, km=km, timeout=None,
                                    resources={"metadata": {"path": str(path.parent)}}) # run from the notebook's folder
            try:
                client.execute()
            finally:
                nbformat.write(nb, path) # saved with its outputs, so an error is visible in the notebook
                if km.has_kernel:
                    km.shutdown_kernel(now=True) # nbclient leaves a kernel it was given running; free its memory
        print(f"{rel} done in {time.perf_counter() - start:.0f} s", flush=True)


def build() -> None:
    run("build.py") # LightGBM tables per station
    run("build.py", "graph") # graph model inputs


def tests() -> None:
    run("-m", "pytest", "tests", "-q") # needs the built tables


STEPS = [
    ("1. Machine and versions", machine_info),
    ("2. Build: tables, then graph inputs", build),
    ("3. Tests", tests),
    ("4. Notebooks", run_notebooks),
]


def main() -> None:
    times = {}
    for name, step in STEPS:
        header(name)
        start = time.perf_counter()
        try:
            step()
        except Exception as err: # a failed build, test or notebook cell
            print(f"\nFAILED at step '{name}' after {time.perf_counter() - start:.0f} s: {type(err).__name__}: {err}")
            sys.exit(1)
        times[name] = time.perf_counter() - start
        print(f"\n{name}: {times[name]:.0f} s")

    header("5. Summary")
    for f in sorted(p for p in RESULTS.iterdir() if p.is_file() and not p.name.startswith(".")):
        print(f"{f.name:<40} {f.stat().st_size / 1024:>10,.1f} KB")
    print()
    for name, seconds in times.items():
        print(f"{name:<40} {seconds:>8.0f} s")
    print(f"{'total':<40} {sum(times.values()):>8.0f} s")


if __name__ == "__main__":
    main()
