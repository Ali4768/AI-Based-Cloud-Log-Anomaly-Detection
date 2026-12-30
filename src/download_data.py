"""Download LogHub datasets from Zenodo and check they are not damaged.

Run: python -m src.download_data openstack hdfs
"""
import hashlib
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

RAW_DIR = Path("data/raw")
PAGE_URL = "https://zenodo.org/records/8196385"
BASE_URL = f"{PAGE_URL}/files"
USER_AGENT = ("cloud-log-anomaly-detection/1.0 "
              "(+https://github.com/Ali4768/AI-Based-Cloud-Log-Anomaly-Detection)")
# file name and the MD5 checksum published on the Zenodo page
DATASETS = {
    "openstack": ("OpenStack.tar.gz", "66bd42c07837a094d9b0ea2d036b5713"),
    "hdfs": ("HDFS_v1.zip", "76a24b4d9a6164d543fb275f89773260"),
}


def md5_of(path):
    """Return the MD5 checksum of a file."""
    digest = hashlib.md5()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(name):
    """Download one dataset, unless a correct copy is already here."""
    file_name, md5 = DATASETS[name]
    path = RAW_DIR / file_name
    if path.exists() and md5_of(path) == md5:
        print(f"{file_name}: already downloaded")
        return path
    print(f"{file_name}: downloading...")
    partial = RAW_DIR / f"{file_name}.part"
    request = urllib.request.Request(f"{BASE_URL}/{file_name}?download=1",
                                     headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as file:
            while block := response.read(1024 * 1024):
                file.write(block)
    except urllib.error.URLError as error:
        partial.unlink(missing_ok=True)
        sys.exit(f"Problem: could not download {file_name} ({error}).\n"
                 f"Download it in your browser from {PAGE_URL}\n"
                 f"and move it to {RAW_DIR.resolve()}, then run this command again.")
    if md5_of(partial) != md5:
        partial.unlink()
        sys.exit("Problem: the download is damaged or has changed. Please try again.")
    partial.replace(path)
    print(f"{file_name}: checksum OK, {path.stat().st_size / 1e6:.1f} MB")
    return path


def main():
    names = sys.argv[1:] or list(DATASETS)
    unknown = set(names) - set(DATASETS)
    if unknown:
        sys.exit(f"Problem: unknown dataset {sorted(unknown)}. Choose from {list(DATASETS)}")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = download(name)
        if name == "openstack":
            with tarfile.open(path) as archive:
                archive.extractall(RAW_DIR / "openstack", filter="data")
        # The HDFS zip stays zipped: prepare_hdfs.py reads it directly to save disk space.


if __name__ == "__main__":
    main()
