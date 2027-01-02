"""Download, read and validate the SciFact corpus and labeled claims."""
from __future__ import annotations

import json
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlopen

DATA_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
DATA_FILES = {"corpus.jsonl", "claims_dev.jsonl", "claims_train.jsonl"}


def _download_archive(archive_path: Path) -> None:
    temp_path = archive_path.with_suffix(".download")
    try:
        with urlopen(DATA_URL, timeout=60) as response, temp_path.open("wb") as out:
            shutil.copyfileobj(response, out)
        temp_path.replace(archive_path)
    except OSError as exc:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Could not download the SciFact dataset. Check your internet connection and try again."
        ) from exc


def _extract_archive(archive_path: Path, data_dir: Path) -> None:
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            for member in archive:
                # Write known files by basename only, so no archive path can escape data_dir.
                name = Path(member.name).name
                if member.isfile() and name in DATA_FILES:
                    with archive.extractfile(member) as source, (data_dir / name).open("wb") as out:
                        shutil.copyfileobj(source, out)
    except (tarfile.TarError, EOFError, OSError) as exc:
        archive_path.unlink(missing_ok=True)
        raise RuntimeError(
            "The downloaded SciFact archive is invalid. Run again to download a fresh copy."
        ) from exc


def _data_file(name: str, data_dir: str | Path) -> Path:
    data_dir = Path(data_dir)
    path = data_dir / name
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        archive_path = data_dir / "scifact.tar.gz"
        if not archive_path.exists():
            _download_archive(archive_path)
        _extract_archive(archive_path, data_dir)
    if not path.exists():
        raise FileNotFoundError(f"The SciFact archive did not contain {name}.")
    return path


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL in {path} (line {number}): {exc.msg}") from exc
    if not rows:
        raise ValueError(f"{path} is empty.")
    return rows


def load_corpus(data_dir: str | Path = "data") -> list[dict]:
    corpus = _read_jsonl(_data_file("corpus.jsonl", data_dir))
    for doc in corpus:
        doc["doc_id"] = str(doc["doc_id"])
        doc["abstract"] = [sentence.strip() for sentence in doc["abstract"] if sentence.strip()]
        doc["text"] = " ".join([doc["title"], *doc["abstract"]])
    return corpus


def load_claims(split: str, data_dir: str | Path = "data") -> list[dict]:
    """Load labeled claims. SciFact's test labels are not public, so only train and dev exist."""
    if split not in {"train", "dev"}:
        raise ValueError("split must be train or dev")
    return _read_jsonl(_data_file(f"claims_{split}.jsonl", data_dir))
