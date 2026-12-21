"""Pytest configuration: import faiss before numpy/torch to prevent Windows OpenMP DLL init conflicts."""

import faiss  # noqa: F401
