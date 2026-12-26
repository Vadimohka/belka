# Belka runtime overlay

Edit the sources here and the patch logic under `ops/local/`. The generated
checkout in `.workspace/nanochat` is disposable only if all local edits and
artifacts are backed up. Preserve its `.belka-originals` for verification.

`configs/nanochat_upstream.json` pins the upstream revision, Python modules,
`pyproject.toml` and `uv.lock`. The installer delegates to
`ops/local/patch_nanochat_runtime.py`, which builds the overlay, checks for
unrecognized edits and writes `BELKA_RUNTIME_MANIFEST.json`. Dtype selection
uses the shared runtime policy. The generated engine, checkpoint loader,
dataloader, loss and SFT scripts all participate in the same verification.

To refresh an installed checkout after **reviewed** changes, run from the project root

```bash
runtime="${NANOCHAT_DIR:-$PWD/.workspace/nanochat}"
py="${BELKA_PYTHON:-$runtime/.venv/bin/python}"
"$py" ops/local/patch_nanochat_runtime.py --nanochat-dir "$runtime"
"$py" ops/local/verify_nanochat_patch.py --nanochat-dir "$runtime" --runtime-only --require-dtype-patch
bash owner.sh doctor
bash ops/local/test_offline.sh
```

Verification regenerates the expected outputs from the original locked sources
in a temporary directory. If originals are missing or a local edit is detected,
preserve the checkout and install into a fresh directory. A runtime change
invalidates existing plans and hardware measurements.
