"""Two-tower session-based retrieval.

A two-tower (bi-encoder) retrieval model for e-commerce sessions, simple baselines and one
offline evaluation protocol that scores all of them.
"""

import os

# faiss and torch each vendor libomp on macOS; loading both trips a duplicate-OpenMP abort.
# Allow the duplicate runtime (the documented workaround) unless the user overrides it.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "0.1.0"
