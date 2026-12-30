"""Download the OpenStack logs from LogHub (hosted on Zenodo) and unpack them.

Run: python -m src.download_data
"""
import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/records/8196385/files/OpenStack.tar.gz?download=1"
MD5 = "66bd42c07837a094d9b0ea2d036b5713"  # published on the Zenodo page
RAW_DIR = Path("data/raw")
ARCHIVE = RAW_DIR / "OpenStack.tar.gz"
OUT_DIR = RAW_DIR / "openstack"


def md5_of(path):
    """Return the MD5 checksum of a file."""
    digest = hashlib.md5()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download():
    """Download the archive, unless a correct copy is already here."""
    if ARCHIVE.exists() and md5_of(ARCHIVE) == MD5:
        print("Archive already downloaded.")
        return
    print("Downloading OpenStack logs (about 5 MB)...")
    partial = ARCHIVE.with_suffix(".part")
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as file:
        while block := response.read(1024 * 1024):
            file.write(block)
    if md5_of(partial) != MD5:
        partial.unlink()
        sys.exit("Problem: the download is damaged or has changed. Please try again.")
    partial.replace(ARCHIVE)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    download()
    print("Checksum OK. Unpacking...")
    with tarfile.open(ARCHIVE) as archive:
        archive.extractall(OUT_DIR, filter="data")
    for path in sorted(p for p in OUT_DIR.rglob("*") if p.is_file()):
        print(f"  {path.relative_to(OUT_DIR)}  {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
