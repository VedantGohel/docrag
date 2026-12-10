# %% [markdown]
# # DocRAG Kaggle session
#
# Pushed by `docrag kaggle push <session>` (the first cell is replaced with that session's
# parameters). It clones the repo at a pinned commit, installs exactly what `uv.lock` pins
# (on a GPU session the CPU torch wheels are replaced by CUDA builds of the same versions),
# reads the API keys from Kaggle Secrets into the environment of this process only, and runs
# `python -m docrag.remote.runner <session>`, which assembles the inputs, runs the session's
# steps and leaves `summary.json`, `summary.md`, `ledgers.json` and the data in
# /kaggle/working.
#
# Secret values are never printed, logged or written to any file; only their names are shown.
# Attach them to this notebook: Add-ons -> Secrets -> tick MISTRAL_API_KEY, GEMINI_API_KEY and
# DOCRAG_EDGAR_USER_AGENT.

# %%
PARAMS: dict = {
    "session": "0",
    "repo": "https://github.com/VedantGohel/docrag",
    "commit": "main",
    "gpu": True,
    "uv_version": "0.12.7",
    "python": "3.12",
    "torch": {"version": "2.13.0", "torchvision": "0.28.0", "index_urls": [None]},
    "secrets": ["MISTRAL_API_KEY", "GEMINI_API_KEY", "DOCRAG_EDGAR_USER_AGENT"],
    "required_secrets": [],
}

# %%
# ruff: noqa: E402  (in the notebook the PARAMS cell comes first)
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_DIR = Path("/tmp/docrag")


def sh(args: list[str], env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    print("$", " ".join(args), flush=True)
    subprocess.run(args, check=True, env=env, cwd=cwd)


def load_secrets(names: list[str], required: list[str]) -> dict[str, str]:
    """Kaggle Secrets -> a dict for the runner's environment. Values are never printed."""
    try:
        from kaggle_secrets import UserSecretsClient

        client = UserSecretsClient()
    except Exception:  # not on Kaggle, or secrets unavailable
        client = None
    found: dict[str, str] = {}
    errors: dict[str, str] = {}  # exception TYPE per missing secret (never a value)
    for name in names:
        try:
            value = client.get_secret(name) if client is not None else None
        except Exception as e:
            value, errors[name] = None, type(e).__name__
        if value:
            found[name] = value
    missing = [n for n in names if n not in found]
    print(f"secrets attached: {sorted(found)}; not attached: {missing} {errors}", flush=True)
    lost = [n for n in required if n not in found]
    if lost:
        raise RuntimeError(
            f"this session needs the Kaggle Secrets {lost}: Kaggle gives secrets only to runs "
            "started from the notebook editor (Edit -> Add-ons -> Secrets -> tick them -> Save "
            "Version -> Save & Run All), not to runs started with `kaggle kernels push`"
        )
    return found


def cuda_ok(python: Path) -> bool:
    code = "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
    return subprocess.run([str(python), "-c", code]).returncode == 0


def install() -> Path:
    sh([sys.executable, "-m", "pip", "install", "-q", f"uv=={PARAMS['uv_version']}"])
    if not REPO_DIR.exists():
        sh(["git", "clone", "--quiet", PARAMS["repo"], str(REPO_DIR)])
    sh(["git", "-C", str(REPO_DIR), "checkout", "--quiet", PARAMS["commit"]])
    sh(["uv", "sync", "--frozen", "--no-dev", "--python", PARAMS["python"]], cwd=REPO_DIR)
    python = REPO_DIR / ".venv" / "bin" / "python"
    if PARAMS["gpu"]:
        t = PARAMS["torch"]
        for url in t["index_urls"]:
            args = ["uv", "pip", "install", "--python", str(python), "--reinstall"]
            args += [f"torch=={t['version']}", f"torchvision=={t['torchvision']}"]
            if url:
                args += ["--index-url", url]
            try:
                sh(args, cwd=Path("/"))  # outside the project: its CPU index must not apply
            except subprocess.CalledProcessError:
                continue
            if cuda_ok(python):
                break
        else:
            raise RuntimeError(f"no CUDA build of torch {t['version']} sees the GPU here")
    return python


def main() -> None:
    t0 = time.time()
    env = dict(os.environ)
    env.update(load_secrets(PARAMS["secrets"], PARAMS["required_secrets"]))
    python = install()
    print(f"installed in {time.time() - t0:.0f} s", flush=True)
    sh([str(python), "-m", "docrag.remote.runner", PARAMS["session"]], env=env, cwd=REPO_DIR)


if __name__ == "__main__":
    main()
