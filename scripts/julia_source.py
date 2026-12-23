"""Read the Julia binding source in module include order for static API checks."""

import re
from pathlib import Path


def read_julia_source(path: Path) -> str:
    # Preserve docstrings verbatim, including the module's example include().
    def expand(match: re.Match[str]) -> str:
        filename = match.group(1)
        if filename is None:
            return match.group(0)
        return read_julia_source(path.parent / filename)

    return re.sub(
        r'""".*?"""|^[ \t]*include\("([^"\n]+\.jl)"\)[ \t]*(?:#[^\n]*)?$',
        expand,
        path.read_text(encoding="utf-8"),
        flags=re.MULTILINE | re.DOTALL,
    )
