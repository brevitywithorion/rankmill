"""Read BEIR-style datasets. Relevance labels stay outside the ranker."""

import csv
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
FILES = ("corpus.jsonl", "queries.jsonl", "qrels/train.tsv", "qrels/test.tsv")


def download(folder: Path):
    if folder.exists() or folder.is_symlink():
        if not folder.is_dir():
            raise ValueError(f"{folder} already exists and is not a directory")
        missing = [name for name in FILES if not (folder / name).is_file()]
        if not missing:
            return
        missing_list = ", ".join(missing)
        raise ValueError(
            f"{folder} already exists but is missing dataset file(s): {missing_list}"
        )
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        archive = Path(tmp) / "scifact.zip"
        with urlopen(URL, timeout=60) as response:
            archive.write_bytes(response.read())
        if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
            raise ValueError("SciFact checksum mismatch")
        with ZipFile(archive) as source:
            for name in FILES:
                source.extract("scifact/" + name, tmp)
        (Path(tmp) / "scifact").rename(folder)


@contextmanager
def _open_dataset(path):
    try:
        with path.open(encoding="utf-8-sig") as stream:
            yield stream
    except UnicodeDecodeError:
        raise ValueError(f"{path}: dataset file is not valid UTF-8") from None


def read_rows(path):
    rows = {}
    with _open_dataset(path) as stream:
        for line, raw in enumerate(stream, 1):
            if not raw.strip():
                # Blank lines are harmless in JSONL; the enumerate
                # keeps line numbers equal to the real file lines.
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line} invalid JSON: {exc.msg}") from None
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line} expected JSON object")
            missing = [field for field in ("_id", "text") if field not in row]
            if missing:
                fields = ", ".join(missing)
                raise ValueError(f"{path}:{line} missing required field(s): {fields}")
            raw_id = row["_id"]
            # A null or list ID would become "None" or "[1, 2]" and could
            # never match a qrels entry: reject early with the real line.
            if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
                raise ValueError(f"{path}:{line} _id must be a string or integer")
            if isinstance(raw_id, str):
                trimmed = raw_id.strip()
                if not trimmed:
                    raise ValueError(f"{path}:{line} _id must not be empty")
                if raw_id != trimmed:
                    raise ValueError(f"{path}:{line} _id must not have leading or trailing whitespace")
            key = str(raw_id)
            if (
                key in rows
                or not isinstance(row["text"], str)
                or not isinstance(row.get("title", ""), str)
            ):
                raise ValueError(f"{path}:{line} duplicate ID or invalid text")
            rows[key] = row
    if not rows:
        raise ValueError(f"empty file: {path}")
    return rows


def judgments(path, docs, queries):
    labels = {}
    seen = {}
    with _open_dataset(path) as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        columns = reader.fieldnames or []
        seen_columns = set()
        for column in columns:
            if column in seen_columns:
                raise ValueError(f"{path}:{reader.line_num} duplicate qrels column {column!r}")
            seen_columns.add(column)
        missing = [
            column for column in ("query-id", "corpus-id", "score")
            if column not in seen_columns
        ]
        if missing:
            raise ValueError(
                f"{path}: qrels header is missing column(s): {', '.join(missing)}"
            )
        for row in reader:
            # DictReader skips blank lines, so reader.reader.line_num gives the real line.
            line = reader.reader.line_num
            if None in row:
                raise ValueError(f"{path}:{line} too many fields for the qrels header")
            q, d = row["query-id"], row["corpus-id"]
            for column, value in (("query-id", q), ("corpus-id", d)):
                if value is not None and value != value.strip():
                    raise ValueError(
                        f"{path}:{line} {column} must not have leading or trailing whitespace"
                    )
            try:
                grade = int(row["score"])
            except (TypeError, ValueError):
                raise ValueError(
                    f"{path}:{line} score must be a whole number, "
                    f"got {row['score']!r}"
                ) from None
            if q not in queries or d not in docs or grade < 0:
                raise ValueError(
                    f"{path}:{line} invalid judgment {q}, {d} "
                    "(unknown query or document, or a negative grade)"
                )
            previous = seen.setdefault((q, d), grade)
            if previous != grade:
                raise ValueError(
                    f"{path}:{line} conflicting judgments for "
                    f"{q}, {d}: {previous} and {grade}"
                )
            if grade:
                labels.setdefault(q, {})[d] = grade
    if not labels:
        raise ValueError(f"no positive judgments in {path}")
    return labels


def _fingerprint(folder, names):
    digest = hashlib.sha256()
    for name in names:
        file_digest = hashlib.sha256()
        with (folder / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(64 * 1024), b""):
                file_digest.update(chunk)
        digest.update(file_digest.digest())
    return digest.hexdigest()


def fingerprint(folder):
    return _fingerprint(folder, FILES[:3])


def holdout_fingerprint(folder):
    return _fingerprint(folder, FILES)
