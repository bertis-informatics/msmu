"""Deprecation warnings that point at the caller's line."""

import os
import warnings

# A deprecation warning is attributed to the first frame outside msmu's own files, so it points at
# the caller's line however many frames the provenance decorator puts in between.
_MSMU_PACKAGE_DIRECTORY = os.path.join(os.path.dirname(os.path.dirname(__file__)), "")


def warn_deprecated(message: str) -> None:
    """Emit ``message`` as a `DeprecationWarning` attributed to the caller outside msmu."""
    warnings.warn(message, DeprecationWarning, skip_file_prefixes=(_MSMU_PACKAGE_DIRECTORY,))
