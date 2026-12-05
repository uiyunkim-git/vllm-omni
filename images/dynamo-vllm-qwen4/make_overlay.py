"""Build the Qwen4 tokenizer overlay model dir inside the HF cache, if missing.

Runs as the deployment's OMNI_PRELAUNCH_HOOK (env) before dynamo.vllm starts:

    env: {"OMNI_PRELAUNCH_HOOK": "/opt/omni/make_overlay.py"}

Dynamo 1.7.0's Rust frontend cannot load Qwen4's tiktoken tokenizer, so the
model is served from an overlay dir: relative symlinks to every top-level file
of the HF snapshot, with tokenizer-compat/tokenizer.json and our
chat_template.jinja (reasoning_effort 'none' -> 'off' alias) at the top level.
Every host must produce byte-identical non-weight files, or the frontend
rejects the later hosts' workers (model card checksum).
"""
import os
import shutil
import sys

REPO = "Qwen/Qwen4-35B-A3B-FP8"
HF_HOME = os.environ.get("HF_HOME", "/root/.cache/huggingface")
OVERLAY = os.path.join(HF_HOME, "local", "Qwen4-35B-A3B-FP8-dynamo")
SRC = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    if os.path.isfile(os.path.join(OVERLAY, "tokenizer.json")):
        return 0
    repo_dir = os.path.join(HF_HOME, "hub", "models--" + REPO.replace("/", "--"))
    rev = open(os.path.join(repo_dir, "refs", "main")).read().strip()
    snap = os.path.join(repo_dir, "snapshots", rev)
    tmp = OVERLAY + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for name in sorted(os.listdir(snap)):
        if os.path.isfile(os.path.join(snap, name)):
            os.symlink(os.path.relpath(os.path.join(snap, name), OVERLAY), os.path.join(tmp, name))
    shutil.copyfile(os.path.join(snap, "tokenizer-compat", "tokenizer.json"), os.path.join(tmp, "tokenizer.json"))
    os.chmod(os.path.join(tmp, "tokenizer.json"), 0o444)
    for name in ("chat_template.jinja", "README-dynamo-overlay.txt"):
        shutil.copyfile(os.path.join(SRC, "overlay", name), os.path.join(tmp, name))
    shutil.rmtree(OVERLAY, ignore_errors=True)
    os.rename(tmp, OVERLAY)
    print(f"[make_overlay] built {OVERLAY} from snapshot {rev}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
