#!/usr/bin/env python3
"""Run the code of the tutorial, and write its figures and its printed output into the page.

Usage, after a change of the code in tutorial.md: python docs/make_tutorial.py
"""

import contextlib
import io
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DOCS = Path(__file__).resolve().parent / "src"
PAGE = DOCS / "content" / "docs" / "tutorial.md"
# a block of code, and the block with its output if there is one
BLOCK = re.compile(r"```python\n(.*?)```(\n\n```text\n(.*?)```)?", re.S)


def run(page: str, figures: Path) -> list[str]:
    """Run the blocks of the page in order, save the figures, and return what each block prints."""
    names: dict = {}
    saved = []

    def show() -> None:
        saved.append(figures / f"tutorial-{len(saved) + 1}.png")
        plt.savefig(saved[-1], dpi=150, bbox_inches="tight")
        plt.close()

    original, plt.show = plt.show, show
    try:
        printed = []
        for block in BLOCK.finditer(page):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                exec(block[1], names)
            printed.append(output.getvalue())
        return printed
    finally:
        plt.show = original


def main() -> None:
    page = PAGE.read_text()
    (DOCS / "assets").mkdir(exist_ok=True)
    printed = iter(run(page, DOCS / "assets"))

    def with_output(block: re.Match) -> str:
        text = next(printed)
        return f"```python\n{block[1]}```" + (f"\n\n```text\n{text}```" if text else "")

    PAGE.write_text(BLOCK.sub(with_output, page))


if __name__ == "__main__":
    main()
