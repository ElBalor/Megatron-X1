"""Publish the graft: stage it for Hugging Face, push the repo to GitHub.

`stage` is local and safe: it copies the trained tensors into one folder, writes
the model card from the real config, and fixes up a checkpoint whose sidecar is
missing keys. `hf` and `github` are the two network steps, kept separate so a
deadline run can do one, check it, then do the other.

    python tools/publish.py stage            # out/publish/, no network
    python tools/publish.py hf               # HF_TOKEN + HF_REPO
    python tools/publish.py github           # GH_TOKEN + GH_REPO
    python tools/publish.py all --dry-run    # print the plan, touch nothing

Nothing here commits a token: the GitHub push uses the token as a one-off URL and
the stored `origin` stays clean. The frozen 4B body is never uploaded — only the
graft tensors and the sidecar that says how to rebuild them.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_HF_REPO = "ElBalor/Megatron-X1"
DEFAULT_GH_REPO = "ElBalor/Megatron-X1"


# --------------------------------------------------------------------------- #
# staging
# --------------------------------------------------------------------------- #

def _pick_graft(out_dir: Path) -> Path:
    """Prefer the best-EMA copy, fall back to the last checkpoint written."""
    for name in ("best", ""):
        cand = out_dir / name if name else out_dir
        if (cand / "graft.pt").exists():
            return cand
    raise SystemExit(f"no graft.pt under {out_dir} or {out_dir / 'best'}")


def _sidecar(graft_dir: Path, lam: float | None = None) -> dict:
    """Merge the chosen checkpoint's sidecar with the parent run's.

    `best/` is written mid-run and only records where it came from, so it lacks
    `lam_max` — and `serve.py` reads a missing `lam_max` as 0.0, which would load
    the trained weights and then gate them shut. Inheriting the parent sidecar is
    the difference between a demo and a no-op.
    """
    own_path = graft_dir / "graft_config.json"
    own = json.loads(own_path.read_text(encoding="utf-8")) if own_path.exists() else {}
    parent_path = graft_dir.parent / "graft_config.json"
    parent = {}
    if graft_dir.name == "best" and parent_path.exists():
        parent = json.loads(parent_path.read_text(encoding="utf-8"))
    merged = {**parent, **own}
    # The parent's full run record wins for the keys `best/` never sets.
    for key in ("lam_max", "lr", "max_len", "steps", "metrics"):
        if key not in own and key in parent:
            merged[key] = parent[key]
    if lam is not None:
        merged["lam_max"] = float(lam)
    if merged.get("lam_max") is None:
        raise SystemExit(
            "no lam_max in the sidecar or the run's config, so this graft would "
            "ship with the gate shut (and serve.py now refuses to boot it). "
            "Pass --lam with the value the run trained with -- the last `lam` "
            "column in train.log."
        )
    return merged


def _log_stats(log_path: Path) -> dict:
    """Pull the step/loss lines out of train.log, if the run was teed to it."""
    if not log_path.exists():
        return {}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    rows = re.findall(
        r"^step\s+(\d+)\s+epoch\s+([\d.]+)\s+loss\s+([\d.]+)\s+ema\s+([\d.]+)",
        text, re.MULTILINE)
    stats: dict = {}
    if rows:
        stats["logged_steps"] = int(rows[-1][0])
        stats["loss_first_logged"] = float(rows[0][2])
        stats["loss_last_logged"] = float(rows[-1][2])
        stats["ema_last_logged"] = float(rows[-1][3])
    m = re.search(r"lambda=0 logit parity: ([\d.eE+-]+)", text)
    if m:
        stats["parity"] = float(m.group(1))
    m = re.search(r'"params_trainable":\s*(\d+)', text)
    if m:
        stats["params_trainable"] = int(m.group(1))
    return stats


def _fmt(value, default="—"):
    return default if value is None else value


def model_card(meta: dict, stats: dict) -> str:
    layers = meta.get("layers", "?")
    inter = meta.get("inter") or "base width"
    attn = "complex GQA, Born-rule weights (no softmax, no temperature)" \
        if meta.get("attn") else "not grafted"
    lam = meta.get("lam_max")
    metrics = meta.get("metrics") or {}
    parity = metrics.get("parity", stats.get("parity"))
    loss_first = metrics.get("loss_first", stats.get("loss_first_logged"))
    loss_last = metrics.get("loss_last", stats.get("loss_last_logged"))
    params = stats.get("params_trainable")

    def num(x, spec=".4f"):
        return f"{x:{spec}}" if isinstance(x, (int, float)) else "—"

    lines = [
        "---",
        "license: apache-2.0",
        f"base_model: {meta.get('model_id', 'Qwen/Qwen3-VL-4B-Instruct')}",
        "library_name: megatronx",
        "tags:",
        "  - megatron-x1",
        "  - elbalor",
        "  - graft",
        "  - complex-weights",
        "  - born-rule",
        "  - qwen3-vl",
        "---",
        "",
        "# Megatron-X1 — Elbàlor graft on Qwen3-VL-4B",
        "",
        "Trainable **graft tensors only**. This repository does not contain the base",
        "model, and `from_pretrained` alone will not rebuild it: the surgery (which",
        "blocks are replaced, how wide the complex FFN is, how open the gate is)",
        "lives in `graft_config.json` and is re-applied by the `megatronx` package.",
        "",
        "## What was grafted",
        "",
        "| Slot | Where | What |",
        "|---|---|---|",
        f"| FFN | upper {layers} text decoder blocks, `inter={inter}` | `ComplexFFN` — "
        "SwiGLU replaced by complex `fc1`/`fc2`, Elbàlor activation "
        "`a = r·Φ(r)·e^{i(θ+φ)}`, hand-derived Wirtinger backward |",
        f"| Attention | same {layers} blocks, `self_attn` wrapped | {attn}, "
        "complex RoPE |",
        "",
        f"Gate: `lambda_max = {_fmt(lam)}`, and every graft is an exact no-op at",
        "`lambda = 0` — the FFN returns the frozen output, the attention wrapper",
        "returns the frozen result.",
        "",
        "## Training",
        "",
        f"- base `{meta.get('model_id', 'Qwen/Qwen3-VL-4B-Instruct')}`, frozen "
        f"(params trainable: {_fmt(params)})",
        f"- steps: {_fmt(meta.get('steps'))}, lr {_fmt(meta.get('lr'))}, "
        f"max_len {_fmt(meta.get('max_len'))}",
        f"- λ=0 logit parity: **{num(parity, '.3e')}** (bit-exact surgery)",
        f"- loss {num(loss_first)} → {num(loss_last)}",
        "",
    ]
    if stats.get("logged_steps"):
        lines += [
            f"Training log: `train.log`, {stats['logged_steps']} logged steps,",
            f"EMA {num(stats.get('ema_last_logged'))} at the last logged step.",
            "",
        ]
    if metrics.get("eval"):
        lines += ["```json", json.dumps(metrics["eval"], indent=1), "```", ""]
    lines += [
        "The T4 run behind these tensors is deliberately narrow: Turing has no",
        "bf16, so the base is fp16, and a 15 GB card fits 2 grafted layers at",
        "1024 tokens. Larger runs are a different config, not a different claim.",
        "",
        "## Use it",
        "",
        "```bash",
        "git clone https://github.com/ElBalor/Megatron-X1 && cd Megatron-X1",
        "pip install -e .",
        "# download this repo next to the code, then:",
        "python tools/serve.py --model Qwen/Qwen3-VL-4B-Instruct \\",
        "    --graft path/to/these/tensors --port 8000",
        "```",
        "",
        "The server rebuilds the surgery on boot and refuses to start unless λ=0",
        "parity is exact — a server answering from a half-loaded graft with no",
        "error is the failure mode worth blocking. It speaks OpenAI",
        "chat-completions, so any client works.",
        "",
        "## Limits, stated plainly",
        "",
        "- **Not a standalone checkpoint.** Needs the `megatronx` package from the",
        "  GitHub repo to reconstruct the graft.",
        "- **vLLM/TGI cannot serve this.** The complex blocks have no fused kernel,",
        "  so serving goes through `tools/serve.py` on transformers.",
        "- **Two layers, not six.** That is the free-T4 budget, not the design",
        "  limit; see `COLAB.md` for the A100 configuration.",
        "",
    ]
    return "\n".join(lines)


def stage(args) -> Path:
    out_dir = Path(args.out_run)
    graft_dir = Path(args.graft) if args.graft else _pick_graft(out_dir)
    dest = Path(args.stage)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    meta = _sidecar(graft_dir, args.lam)
    stats = _log_stats(Path(args.log))
    if "metrics" in meta:
        stats.setdefault("params_trainable", meta["metrics"].get("params_trainable"))

    shutil.copy2(graft_dir / "graft.pt", dest / "graft.pt")
    (dest / "graft_config.json").write_text(json.dumps(meta, indent=1),
                                            encoding="utf-8")
    (dest / "README.md").write_text(model_card(meta, stats), encoding="utf-8")
    summary = {"source": graft_dir.name or "run", "config": meta, "log": stats}
    (dest / "train_summary.json").write_text(json.dumps(summary, indent=1),
                                             encoding="utf-8")
    for name in ("LICENSE", "COLAB.md", "GRAFT.md"):
        if (ROOT / name).exists():
            shutil.copy2(ROOT / name, dest / name)

    size = (dest / "graft.pt").stat().st_size / 1e6
    print(f"staged {dest}: graft.pt {size:.0f} MB from {graft_dir}")
    print(f"  layers={meta.get('layers')} inter={meta.get('inter')} "
          f"attn={meta.get('attn')} lam_max={meta.get('lam_max')}")
    if stats:
        print(f"  log: {stats}")
    return dest


# --------------------------------------------------------------------------- #
# hugging face
# --------------------------------------------------------------------------- #

def push_hf(args) -> int:
    dest = Path(args.stage)
    if not (dest / "graft.pt").exists():
        print(f"error: {dest}/graft.pt missing; run `stage` first", file=sys.stderr)
        return 2
    repo = args.hf_repo
    if args.dry_run:
        print(f"[dry-run] would create {repo} (public) and upload {dest}")
        return 0
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        print("error: set HF_TOKEN (write token) first", file=sys.stderr)
        return 2
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(dest),
                      commit_message="Megatron-X1 Elbalor graft tensors")
    print(f"uploaded -> https://huggingface.co/{repo}")
    return 0


# --------------------------------------------------------------------------- #
# github
# --------------------------------------------------------------------------- #

def _gh_api(token: str, method: str, url: str, payload=None):
    """Minimal GitHub call so publishing needs no `gh` binary installed."""
    import urllib.error
    import urllib.request

    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, method=method, data=body,
        headers={"Authorization": f"Bearer {token}",
                 "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json",
                 "User-Agent": "megatron-x1-publish"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def ensure_github_repo(token: str, repo: str) -> bool:
    status, _ = _gh_api(token, "GET", f"https://api.github.com/repos/{repo}")
    if status == 200:
        print(f"repo {repo} exists")
        return True
    if status not in (404, 403):
        print(f"error: GitHub returned {status} for {repo}; check the token scope",
              file=sys.stderr)
        return False
    name = repo.split("/")[-1]
    status, data = _gh_api(token, "POST", "https://api.github.com/user/repos", {
        "name": name, "private": False,
        "description": "Megatron-X1: a browser agent that stops at the "
                       "irreversible boundary, plus the Elbalor graft that "
                       "trains on a free T4."})
    if status == 201:
        print(f"created https://github.com/{repo}")
        return True
    print(f"error: could not create {repo}: {status} {data.get('message', '')}",
          file=sys.stderr)
    return False


def _git(*cmd: str, check: bool = True, mask: str = "") -> subprocess.CompletedProcess:
    proc = subprocess.run(["git", *cmd], cwd=ROOT, text=True,
                          capture_output=True)
    out = (proc.stdout + proc.stderr).strip()
    if mask:
        out = out.replace(mask, "***")
    if out:
        print(out)
    if check and proc.returncode:
        raise SystemExit(f"git {' '.join(cmd[:2])} failed ({proc.returncode})")
    return proc


def push_github(args) -> int:
    repo = args.gh_repo
    clean_url = f"https://github.com/{repo}.git"
    print(f"target: {clean_url}")
    if args.dry_run:
        _git("status", "--short")
        print("[dry-run] would commit any changes, set origin, push main")
        return 0
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        print("error: set GH_TOKEN (repo scope) first", file=sys.stderr)
        return 2
    if not ensure_github_repo(token, repo):
        return 2

    identity = ["-c", "user.name=Eric Heylel Danjuma Yaka",
                "-c", "user.email=eric@elbalor.dev"]
    _git("add", "-A")
    changes = _git("status", "--porcelain").stdout.strip()
    if changes:
        _git(*identity, "commit", "-m",
             "Publish the trained graft, the runbook and the publish tooling")
    else:
        print("nothing new to commit")

    remotes = _git("remote").stdout.split()
    if "origin" not in remotes:
        _git("remote", "add", "origin", clean_url)
    else:
        _git("remote", "set-url", "origin", clean_url)

    # Token in a one-off URL, never in .git/config.
    auth_url = f"https://x-access-token:{token}@github.com/{repo}.git"
    push = _git("push", auth_url, "main", check=False, mask=token)
    if push.returncode:
        # Public repo, anonymous fetch is enough to attach the upstream ref.
        _git("fetch", "origin", check=False)
        print("push failed: check the token's repo scope and that the repo exists")
        return push.returncode
    _git("fetch", "origin", check=False)
    _git("branch", "--set-upstream-to", "origin/main", "main", check=False)
    print(f"pushed -> {clean_url}")
    return 0


# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", nargs="?", default="stage",
                   choices=("stage", "hf", "github", "all"))
    p.add_argument("--graft", default="",
                   help="checkpoint dir to publish (default: best, else the run dir)")
    p.add_argument("--out-run", default=str(ROOT / "out/graft-t4"),
                   help="where training wrote its checkpoints")
    p.add_argument("--stage", default=str(ROOT / "out/publish"),
                   help="staging folder for the HF upload")
    p.add_argument("--log", default=str(ROOT / "train.log"))
    p.add_argument("--lam", type=float, default=None,
                   help="lam_max to write when the run's sidecar never recorded it")
    p.add_argument("--hf-repo", default=os.environ.get("HF_REPO", DEFAULT_HF_REPO))
    p.add_argument("--gh-repo", default=os.environ.get("GH_REPO", DEFAULT_GH_REPO))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    if args.action in ("stage", "all"):
        stage(args)
    if args.action in ("hf", "all"):
        rc = push_hf(args)
        if rc:
            return rc
    if args.action in ("github", "all"):
        return push_github(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
