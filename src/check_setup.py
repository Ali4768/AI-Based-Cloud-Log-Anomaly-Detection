"""Check that Python and the project packages are ready."""
import platform
import sys
from importlib.metadata import PackageNotFoundError, version

PACKAGES = ["numpy", "pandas", "matplotlib", "scikit-learn", "drain3", "torch",
            "fastapi", "uvicorn", "httpx", "pytest"]


def missing_packages(packages):
    """Return the packages that are not installed."""
    missing = []
    for name in packages:
        try:
            print(f"  {name:<14}{version(name)}")
        except PackageNotFoundError:
            print(f"  {name:<14}MISSING")
            missing.append(name)
    return missing


def main():
    print(f"Python  : {platform.python_version()}")
    print(f"Machine : {platform.system()} {platform.machine()}")
    print("Packages:")
    missing = missing_packages(PACKAGES)
    if sys.version_info < (3, 11):
        sys.exit("Problem: please use Python 3.11 or newer.")
    if missing:
        sys.exit(f"Problem: missing {', '.join(missing)}")
    print("Setup OK")


if __name__ == "__main__":
    main()
