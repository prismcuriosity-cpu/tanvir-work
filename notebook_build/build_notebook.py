"""Generator script that builds SwinTrust_CT_CXR_Research_Pipeline.ipynb.

Run:  python build_notebook.py
Produces a validated .ipynb with real, executable cells (no placeholders).
"""
import json
import ast
from pathlib import Path

CELLS = []


def _next_id() -> str:
    return f"cell{len(CELLS):03d}"


def md(text: str) -> None:
    """Append a markdown cell."""
    CELLS.append({
        "cell_type": "markdown",
        "id": _next_id(),
        "metadata": {},
        "source": text.rstrip("\n") + "\n",
    })


def code(text: str) -> None:
    """Append a code cell (Python syntax is validated at build time)."""
    src = text.rstrip("\n")
    # Validate syntax early so we never ship a broken cell.
    try:
        ast.parse(src)
    except SyntaxError as exc:  # pragma: no cover - build-time guard
        raise SyntaxError(f"Cell failed to parse: {exc}\n---\n{src[:400]}") from exc
    CELLS.append({
        "cell_type": "code",
        "id": _next_id(),
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src + "\n",
    })


# ---------------------------------------------------------------------------
# The cells are added by section-builder functions defined in sibling files
# to keep this manageable. Here we just import & call them in order.
# ---------------------------------------------------------------------------
import sections  # noqa: E402

sections.build(md, code)

notebook = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
            "mimetype": "text/x-python",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "pygments_lexer": "ipython3",
            "nbconvert_exporter": "python",
            "file_extension": ".py",
        },
        "authorship_tag": "SwinTrust",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path("SwinTrust_CT_CXR_Research_Pipeline.ipynb")
out.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
n_code = sum(1 for c in CELLS if c["cell_type"] == "code")
n_md = sum(1 for c in CELLS if c["cell_type"] == "markdown")
print(f"Wrote {out} with {len(CELLS)} cells ({n_code} code, {n_md} markdown)")
