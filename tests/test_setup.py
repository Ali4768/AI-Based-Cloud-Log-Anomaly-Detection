from src.check_setup import PACKAGES, missing_packages


def test_all_packages_are_installed():
    assert missing_packages(PACKAGES) == []
