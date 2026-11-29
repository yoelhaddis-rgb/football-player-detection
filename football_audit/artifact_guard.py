"""Fail CI if protected data or oversized artifacts are tracked by Git."""

import subprocess
import sys
from pathlib import Path, PurePosixPath

SIZE_LIMIT_BYTES = 100 * 1024 * 1024
PROTECTED_DIRECTORIES = frozenset(
    {
        "data",
        "labels",
        "frames",
        "media",
        "weights",
        "models",
        "runs",
        "predictions",
        "overlays",
        "outputs",
        "artifacts",
    }
)
PROTECTED_SUFFIXES = frozenset(
    {
        ".zip",
        ".tar",
        ".gz",
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tif",
        ".tiff",
        ".webp",
        ".mp4",
        ".mkv",
        ".mov",
        ".avi",
        ".webm",
        ".txt",
        ".ckpt",
        ".bin",
        ".h5",
        ".xml",
        ".csv",
        ".jsonl",
        ".npy",
        ".npz",
        ".pkl",
        ".pickle",
        ".pt",
        ".pth",
        ".onnx",
        ".engine",
        ".tflite",
        ".safetensors",
    }
)
# Explicit exceptions: a freely licensed (Wikimedia Commons) photo with model boxes drawn on it.
# It contains no SoccerNet material. Add to this list only with a licence note in the README.
ALLOWED_FILES = frozenset({"docs/img/detection-example.jpg"})


def size_reason(size_bytes: int) -> str | None:
    if size_bytes > SIZE_LIMIT_BYTES:
        return f"file is larger than {SIZE_LIMIT_BYTES // (1024 * 1024)} MiB"
    return None


def protected_file_reason(path: str, size_bytes: int) -> str | None:
    """Return why a tracked path is protected, or None when it is safe to track."""
    normalized = PurePosixPath(path)
    if path in ALLOWED_FILES:
        return size_reason(size_bytes)
    if any(part in PROTECTED_DIRECTORIES for part in normalized.parts):
        return "file is inside a local-only data/output directory"
    if normalized.name == "Labels-GameState.json":
        return "official SoccerNet labels are local-only"
    if normalized.name == "requirements.txt":
        return None
    if normalized.suffix.lower() in PROTECTED_SUFFIXES:
        return f"{normalized.suffix.lower()} is treated as a local data artifact"
    return size_reason(size_bytes)


def main() -> int:
    result = subprocess.run(["git", "ls-files", "-z"], check=True, capture_output=True)
    paths = [
        item.decode("utf-8", errors="surrogateescape")
        for item in result.stdout.split(b"\0")
        if item
    ]
    problems = []
    for path in paths:
        try:
            size_bytes = Path(path).lstat().st_size
        except OSError as exc:
            problems.append(f"{path}: cannot inspect tracked file ({exc})")
            continue
        reason = protected_file_reason(path, size_bytes)
        if reason:
            problems.append(f"{path}: {reason}")
    if problems:
        print("Protected artifacts must not be tracked:", file=sys.stderr)
        print("\n".join(f"- {problem}" for problem in problems), file=sys.stderr)
        return 1
    print(f"Checked {len(paths)} tracked files; no protected artifacts found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
