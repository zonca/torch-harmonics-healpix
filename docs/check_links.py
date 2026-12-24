"""Check that every internal link of the built site, with its anchor, exists (standard library only)."""

import re
import sys
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

DIST = Path(__file__).resolve().parent / "dist"


def main() -> None:
    pages = {f.relative_to(DIST).as_posix(): f.read_text() for f in DIST.rglob("*.html")}
    # the site can live in a directory, as on Read the Docs: the home page says which one
    base = urlsplit(re.search(r'rel="canonical" href="([^"]+)"', pages["index.html"])[1]).path  # type: ignore[index]
    wrong, n = [], 0
    for name, page in pages.items():
        here = "http://site" + base + name.removesuffix("index.html")
        for link in re.findall(r'(?:href|src)="([^"]+)"', page):
            target = urlsplit(urljoin(here, link))
            if target.netloc != "site":
                continue
            n += 1
            path = unquote(target.path)
            file = path.removeprefix(base) + ("index.html" if path.endswith("/") else "")
            if not path.startswith(base) or not (DIST / file).is_file():
                wrong.append(f"{name}: {link}")
            elif target.fragment and file in pages and f'id="{unquote(target.fragment)}"' not in pages[file]:
                wrong.append(f"{name}: {link} (no such section)")
    print(f"{n} internal links on {len(pages)} pages, {len(wrong)} wrong", *wrong, sep="\n")
    sys.exit(bool(wrong) or n == 0)


if __name__ == "__main__":
    main()
