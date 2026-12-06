"""Pytest session bootstrap.

Preloads `numpy` before plugin collection to prevent intermittent Intel MKL `WinDLL`
initialization conflicts (`WinError 1114`) on Windows Anaconda Python environments.
"""

import numpy as _np  # noqa: F401
