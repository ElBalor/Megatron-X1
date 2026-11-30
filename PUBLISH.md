# Publish the run

Three cells, in order, after `train.log` shows the final `saved graft -> out/graft-t4`.
Only the last two touch the network; the first is local and safe to run twice.

Everything below runs from `/content/drive/MyDrive/Megatron-X1`, the same tree the
trainer wrote into, because `out/` is git-ignored and the graft never enters git.

## 1. Tokens, into the environment only

```python
import os, getpass
os.environ["GH_TOKEN"] = getpass.getpass("GitHub token (repo scope): ")
os.environ["HF_TOKEN"] = getpass.getpass("HF token (write): ")
os.environ["GH_REPO"] = "ElBalor/Megatron-X1"
os.environ["HF_REPO"] = "ElBalor/Megatron-X1"
```

`getpass` keeps both tokens out of the notebook output, and neither is ever
written to `.git/config` or a file. Nothing in the repo reads them except
`tools/publish.py`, and nothing it does is echoed back unmasked.

## 2. Stage (local, no network)

```python
!cd "/content/drive/MyDrive/Megatron-X1" && python tools/publish.py stage --lam 0.05
```

`--lam` is not optional for the first run: its sidecars were written by a trainer
that did not record `lam_max`, and both `publish.py` and `serve.py` now refuse to
proceed without it rather than ship a graft with the gate shut. Take the value
from the last `lam` column in `train.log`.

It picks `out/graft-t4/best` when it exists, copies `graft.pt` into
`out/publish/`, and writes the model card from the sidecar — no hand-written
numbers anywhere. Expect roughly:

```
staged out/publish: graft.pt 420 MB from out/graft-t4/best
  layers=2 inter=1024 attn=True lam_max=0.05
  log: {'logged_steps': 799, ...}
```

**`lam_max` must not be `None`.** `best/` was written mid-run, and older copies
of the trainer did not record `lam_max` there; `serve.py` reads a missing
`lam_max` as `0.0`, which loads trained weights and then gates them shut. The
publish tool inherits the value from `out/graft-t4/graft_config.json` to fix that,
and the trainer now writes it directly. Confirm it, once:

```python
!cd "/content/drive/MyDrive/Megatron-X1" && python -c "import json; m=json.load(open('out/publish/graft_config.json')); print({k: m.get(k) for k in ('model_id','layers','inter','attn','lam_max','steps')})"
```

If the final `out/graft-t4/graft.pt` (step 799) trained past the last `best` save,
publish that instead: `--graft out/graft-t4`. Either way the card reflects whichever
one you staged.

Read the card before it goes anywhere:

```python
!sed -n '1,80p' "/content/drive/MyDrive/Megatron-X1/out/publish/README.md"
```

## 3. GitHub

```python
!cd "/content/drive/MyDrive/Megatron-X1" && python tools/publish.py github
```

That creates `ElBalor/Megatron-X1` if it does not exist, commits any change with a
message naming the work, adds a clean `origin` (no token in the URL), pushes
`main`, and attaches the upstream ref. The token is passed as a one-off push URL
and masked in the output. Nothing in the repo carries attribution to any tool.

Prefer to make the repo by hand? Create it empty on GitHub, then run the same
cell — it pushes into it either way.

Verify:

```python
!cd "/content/drive/MyDrive/Megatron-X1" && git log --oneline -3 && git remote -v
```

## 4. Hugging Face

```python
!cd "/content/drive/MyDrive/Megatron-X1" && python tools/publish.py hf
```

Creates the public model repo and uploads `out/publish/` — tensors, sidecar,
card, `COLAB.md`, `GRAFT.md`, `LICENSE`. About 420 MB, so a minute or two on a
Colab connection. Verify from the client side:

```python
from huggingface_hub import HfApi
api = HfApi()
print(api.model_info("ElBalor/Megatron-X1").modelId)
print([f for f in api.list_repo_files("ElBalor/Megatron-X1")])
```

## 5. The two claims that are now false

`AGENT.md` ends with "no trained checkpoint ... the Qwen path has never been
executed on a GPU". After this run that is wrong, and a stale honest-claim section
reads worse than no section. Update it with the real numbers from
`out/graft-t4/graft_config.json`, then push again with step 3:

- base: `Qwen/Qwen3-VL-4B-Instruct`, frozen
- graft: upper 2 text blocks, `inter=1024`, complex FFN + complex GQA
- trainable: 110,132,228 params, 41,962,496 of them complex
- λ=0 parity: `0.000e+00`
- loss: the `loss_first`/`loss_last` values in the sidecar, not rounded up
- hardware: one free Colab T4, fp16, 1024 tokens — say so, and say the 6-layer
  A100 config is unrun

Also add the HF link to the "What is not here" paragraph, and to `README.md` next
to the model description.

## 6. What is still missing after this

Ordered by what a judge sees first:

1. **The demo video** (≤ 3 min): serve `out/graft-t4/best` with
   `tools/serve.py`, drive the agent at it, show the halt at the irreversible
   boundary. Record from step 2's staging, not a re-train.
2. **Trap-pack results committed under `tests/`** — run the pack, commit the
   JSON output, not a paragraph claiming it passed.
3. **`--export-real`** only if hours remain; until then the honest line is that
   serving goes through `tools/serve.py` because the complex blocks have no
   fused kernel.

## Failure modes, and what they mean

| Symptom | Meaning |
|---|---|
| `error: set GH_TOKEN ... first` | the token cell did not run, or ran in another kernel |
| `error: GitHub returned 401/403` | token lacks `repo` scope, or it is a fine-grained token without Contents: write |
| push rejected `non-fast-forward` | the repo has commits you do not have: `git pull --rebase origin main`, then rerun |
| `error: set HF_TOKEN ... first` | same, for HF; needs a *write* token, not read |
| `402` / `403` on HF | repo name taken by another account, or the token's org forbids creation |
| card shows `lam_max=None` | do not upload; rerun `stage` after confirming the parent sidecar has it |
