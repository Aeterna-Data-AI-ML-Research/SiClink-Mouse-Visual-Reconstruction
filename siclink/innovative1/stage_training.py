"""Stream the existing S3 archive on the worker and retain only allowed data files."""

import shutil
import sys
import tarfile
from pathlib import Path, PurePosixPath
from urllib.error import URLError
from urllib.request import urlopen


def needed(task1=False):
    result = set()
    for dataset, mice, days in (("official_dataset", 2, 4), ("demo_dataset", 2, 1)):
        base = PurePosixPath("data", dataset)
        result.update((base / "catalog.json", base / "train/pictures.npz"))
        result.update(base / f"train/mice{mouse}/session{day}.npz"
                      for mouse in range(1, mice + 1) for day in range(1, days + 1))
    if task1:
        base = PurePosixPath("data", "official_dataset", "test", "task1")
        result.update(base / f"mice{mouse}/session{day}.npz"
                      for mouse in (1, 2) for day in range(1, 5))
    return result


def stage(url, task1=False):
    remaining = needed(task1)
    with urlopen(url, timeout=45) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
        for item in archive:
            parts = PurePosixPath(item.name).parts
            if not item.isfile() or "data" not in parts:
                continue
            offset = parts.index("data")
            path = PurePosixPath(*parts[offset:])
            if parts[max(0, offset - 2):offset] == ("sources", "participant_package_en"):
                path = PurePosixPath("data", "demo_dataset", *parts[offset + 1:])
            if path not in remaining:
                continue
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".partial")
            with archive.extractfile(item) as source, partial.open("wb") as handle:
                shutil.copyfileobj(source, handle, length=1024 * 1024)
            partial.replace(target)
            remaining.remove(path)
            print(f"Staged {target}", flush=True)
            if not remaining:
                return
    if remaining:
        raise SystemExit(f"Training archive is missing {', '.join(sorted(map(str, remaining)))}")


if __name__ == "__main__":
    try:
        stage(sys.stdin.readline().strip(), task1="--task1" in sys.argv[1:])
    except URLError as exc:
        raise SystemExit(f"S3 download failed ({type(exc).__name__})") from None
