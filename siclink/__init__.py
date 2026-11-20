"""SiClink competition-owned ML utilities (does not modify vendor sources).

Lives at repo-top ``siclink/`` so it does not collide with vendor
``sources/participant_package_en/src`` (imported as ``src.*``).
"""

from .paths import RepoPaths, find_repo_root, load_paths

__all__ = ["RepoPaths", "find_repo_root", "load_paths"]
