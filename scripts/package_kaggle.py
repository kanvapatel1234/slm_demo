"""Build a private Kaggle input from the two latest NanoMind training states."""
from pathlib import Path
import hashlib
import json
import re
import zipfile


def package(root, destination):
    files = list(root.glob("src/nanomind/*.py"))
    files += [root / "tokenizer/tokenizer.model", root / "qa/facts.jsonl",
              root / "data/tokenized/manifest.json", root / "scripts/package_kaggle.py"]
    files += [root / f"data/tokenized/{split}.tfrecord"
              for split in ("train", "validation", "test")]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_STORED) as archive:
        for run in ("tinystories-pilot", "qa"):
            folder = root / "checkpoints" / run
            manifest = json.loads((folder / "manifest.json").read_bytes())
            assert manifest["model_sha256"] == hashlib.sha256((root / "tokenizer/tokenizer.model").read_bytes()).hexdigest()
            if run == "qa":
                assert manifest["data_sha256"] == hashlib.sha256((root / "qa/facts.jsonl").read_bytes()).hexdigest()
            else:
                assert (folder / "manifest.json").read_bytes() == (root / "data/tokenized/manifest.json").read_bytes()
            state = (folder / "checkpoint").read_text()
            latest = re.search(r'model_checkpoint_path: ".*?(ckpt-\d+)"', state)[1]
            print(run, latest)
            archive.writestr(f"checkpoints/{run}/checkpoint",
                             f'model_checkpoint_path: "{latest}"\nall_model_checkpoint_paths: "{latest}"\n')
            files += [folder / "manifest.json", folder / "metrics.jsonl",
                      folder / f"{latest}.index", folder / f"{latest}.data-00000-of-00001"]
        for path in files:
            archive.write(path, path.relative_to(root).as_posix())
    with zipfile.ZipFile(temp) as archive:
        assert archive.testzip() is None
    temp.replace(destination)
    print(destination, destination.stat().st_size, "bytes")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    package(root, root / "checkpoints/kaggle/nanomind.zip")
