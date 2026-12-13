"""Run all of Stage 1 in order: log versions -> download -> audit/clean."""

from __future__ import annotations

from src.audit import main as run_audit
from src.data import download_hd, download_zas
from src.versions import write_versions


def main() -> None:
    # Quiet first pass: fail early on a broken environment, without pretending
    # the data checksums exist yet.
    write_versions(verbose=False)
    download_zas()
    download_hd()
    run_audit()
    # Second pass: re-log the file with shapes + SHA-256 of everything on disk.
    write_versions()


if __name__ == "__main__":
    main()
