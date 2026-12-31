"""Backward-compatible entry point for the former package name."""

from mafm_audit.cli import generate_report, main

__all__ = ["generate_report", "main"]


if __name__ == "__main__":
    main()
