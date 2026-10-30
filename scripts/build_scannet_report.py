"""Build/publish the ScanNet++ v2 fixed-window before/after review."""

from build_mvs_report import main


if __name__ == "__main__":
    main(expected_dataset="scannetpp")
