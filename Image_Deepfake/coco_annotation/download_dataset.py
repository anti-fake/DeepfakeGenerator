"""Download and verify the COCO artifact annotation dataset from Google Drive."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


RELEASE_NAME = "coco-artifact-annotations-200"
DRIVE_FILE_ID = "1_V1RkGybuVHsEPCq19pG2dQzjsa423wJ"
SHA256 = "6cf939495d3543e30906cc3869925cf96d59e775ec98eb9e3ef8b82bc3655878"


def verify(archive, checksum):
    digest = hashlib.sha256()
    with archive.open("rb") as source:
        for block in iter(lambda: source.read(1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != checksum:
        raise ValueError(f"SHA-256 mismatch for {archive}")


def download(remote, file_id, destination, checksum):
    rclone = shutil.which("rclone")
    if rclone is None:
        raise ValueError("Install rclone and configure a Google Drive remote first.")
    with TemporaryDirectory(prefix=".dataset-download-", dir=destination.parent) as temporary:
        staged = Path(temporary) / destination.name
        subprocess.run(
            [rclone, "backend", "copyid", remote, file_id, str(staged), "--progress"],
            check=True,
        )
        verify(staged, checksum)
        try:
            os.link(staged, destination)
        except FileExistsError:
            verify(destination, checksum)


def extract(archive, name):
    destination = archive.parent / name
    if destination.exists():
        print(f"Dataset directory already exists at {destination}")
        return
    with TemporaryDirectory(prefix=".dataset-extract-", dir=archive.parent) as temporary:
        with ZipFile(archive) as source:
            source.extractall(temporary)
        try:
            (Path(temporary) / name).rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
    print(f"Dataset directory: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", default="drive:", help="Configured rclone remote")
    parser.add_argument("--file-id", help="Google Drive file ID for an exact mirror")
    default_output = Path(__file__).resolve().parent / "outputs" / "datasets"
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--extract", action="store_true", help="Extract the verified archive")
    args = parser.parse_args()

    folder = args.output_dir.resolve()
    archive = folder / f"{RELEASE_NAME}.zip"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if archive.exists():
            verify(archive, SHA256)
        else:
            download(args.remote, args.file_id or DRIVE_FILE_ID, archive, SHA256)
        print(f"Verified archive: {archive}")
        if args.extract:
            extract(archive, RELEASE_NAME)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
