"""Download the DARPA TC Engagement 3 CADETS JSON logs and the ground-truth report.

Source: the public E3 Google Drive folder linked from
https://github.com/darpa-i2o/Transparent-Computing/blob/master/README-E3.md

    pip install gdown
    python scripts/download_cadets.py            # -> data/raw/cadets/

Then unpack each .json.tar.gz (the script does this too unless --no-extract).
Total download is about 1.8 GB.
"""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

import gdown

FILES = {
    # Google Drive file id -> file name (sizes as listed on Drive)
    "1AcWrYiBmgAqp7DizclKJYYJJBQbnDMfb": "ta1-cadets-e3-official.json.tar.gz",  # 558.6 MB
    "1XLCEhf5DR8xw3S-Fimcj32IKnfzHFPJW": "ta1-cadets-e3-official-1.json.tar.gz",  # 905.9 MB
    "1EycO23tEvZVnN3VxOHZ7gdbSCwqEZTI1": "ta1-cadets-e3-official-2.json.tar.gz",  # 341.6 MB
    "1mrs4LWkGk-3zA7t7v8zrhm0yEDHe57QU": "TC_Ground_Truth_Report_E3_Update.pdf",  # 1.2 MB
}


def safe_extract(archive: Path, dest: Path) -> None:
    """Extract a tarball, refusing any member that would land outside dest."""
    dest = dest.resolve()
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            target = (dest / member.name).resolve()
            if not target.is_relative_to(dest) or not (member.isfile() or member.isdir()):
                raise RuntimeError(f"Refusing unsafe archive member: {member.name}")
        tar.extractall(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/raw/cadets")
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for file_id, name in FILES.items():
        path = out / name
        if path.exists():
            print(f"already have {name}")
        else:
            print(f"downloading {name}")
            if gdown.download(id=file_id, output=str(path), quiet=False) is None:
                raise SystemExit(f"Download failed for {name}. Try again later, or download "
                                 f"it in a browser into {out}.")
        if name.endswith(".tar.gz") and not args.no_extract:
            print(f"extracting {name}")
            safe_extract(path, out)

    print("done:", out.resolve())


if __name__ == "__main__":
    main()
