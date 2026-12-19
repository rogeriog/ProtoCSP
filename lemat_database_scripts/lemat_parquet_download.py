"""Compatibility shim: the downloader now ships with the package.
Prefer `protocsp-download` (or `python -m protocsp.download`)."""

from protocsp.download import main

if __name__ == "__main__":
    main()
