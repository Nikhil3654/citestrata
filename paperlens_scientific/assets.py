"""Stage verified inference-only assets; never copy training data or checkpoints."""
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

READER = {'adapter_config.json': 'd9591bd01785f898e93b2e45937cc2d1222a257f9b4916658c8e42adfb527e83', 'adapter_model.safetensors': '94cbd62bc44e944c6142997305c4b9a5d2c829cbe86656a5f011f6e6da8dca69', 'reader_tokenizer.json': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'}
SELECTOR = {'config.json': 'db0c02d5ad2dc84ac6c890d5273dba1991d8cd9c9d62d35f8d427b54f6c5e18b', 'model.safetensors': '28acca1ca0a51baaf554b69140f78102d2829942204e2b2c627e04f93af5df5a', 'special_tokens_map.json': '5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a', 'tokenizer.json': '91f1def9b9391fdabe028cd3f3fcc4efd34e5d1f08c3bf2de513ebb5911a1854', 'tokenizer_config.json': '7b082b48a08a0b5c5939d99472e33addce3d96202155e33f7928cecd171186a0', 'training.json': 'd6aecef0206a2a0847d481a99fcba16fe84c33ec23888b20731324dfd1ddf6ae', 'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'}

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def check_folder(folder, expected):
    for name, digest in expected.items():
        f = Path(folder) / name
        if not f.is_file():
            raise ValueError(f"Missing inference file: {name}")
        if sha(f) != digest:
            raise ValueError(f"Checksum mismatch: {name}")

def verify(root):
    check_folder(Path(root) / "reader", READER)
    check_folder(Path(root) / "selector", SELECTOR)

def stage_bundle(source, target, expected):
    source, target = Path(source), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        for name, digest in expected.items():
            matches = [p for p in source.rglob(name) if p.is_file() and sha(p) == digest]
            if len(matches) != 1:
                raise ValueError(f"Expected one verified {name}; found {len(matches)}")
            shutil.copyfile(matches[0], target / name)
    else:
        with zipfile.ZipFile(source) as z:
            for name, digest in expected.items():
                matches = [i for i in z.infolist() if not i.is_dir() and i.filename.rsplit("/",1)[-1] == name]
                # Never extract paths from an archive. Copy only explicit basenames.
                matched = 0
                for info in matches:
                    if info.file_size > 512 * 1024 * 1024:
                        continue
                    trial = target / (name + ".tmp")
                    with z.open(info) as fi, trial.open("wb") as fo:
                        shutil.copyfileobj(fi, fo)
                    if sha(trial) == digest:
                        matched += 1
                        if matched == 1:
                            trial.replace(target / name)
                    trial.unlink(missing_ok=True)
                if matched != 1:
                    raise ValueError(f"Expected one verified {name}; found {matched}")
    check_folder(target, expected)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v5", type=Path)
    p.add_argument("--v6", type=Path)
    p.add_argument("--out", type=Path, default=Path(os.environ.get("PAPERLENS_SCIENTIFIC_ASSETS", "private_scientific_assets")))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        verify(a.out)
    else:
        if not a.v5 or not a.v6:
            p.error("--v5 and --v6 are required unless --verify is used")
        if a.out.exists():
            p.error("Output already exists; use --verify or a new directory.")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
            staged = Path(tmp) / "assets"
            stage_bundle(a.v5, staged / "reader", READER)
            stage_bundle(a.v6, staged / "selector", SELECTOR)
            verify(staged)
            staged.rename(a.out)
    print("Verified V5 reader and V6 selector. No model downloaded.")

if __name__ == "__main__":
    main()
