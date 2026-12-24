"""Write the reference page from the docstrings of the library, without importing it (standard library only)."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "src" / "torch_harmonics_healpix"
OBJECTS = {"sht.py": ["HealpixSHT", "InverseHealpixSHT"], "models.py": ["SpectralCNN", "SpectralConv", "grid_shape"]}
METHODS = {"SpectralCNN": ["input_maps"]}


def signature(node: ast.FunctionDef, name: str) -> str:
    """The definition in one line for each argument, without ``self``."""
    a = node.args
    first = len(a.args) - len(a.defaults)
    args = [ast.unparse(q) + (f" = {ast.unparse(a.defaults[i - first])}" if i >= first else "")
            for i, q in enumerate(a.args) if q.arg != "self"]
    returns = f" -> {ast.unparse(node.returns)}" if node.returns and node.name != "__init__" else ""
    line = f"{name}({', '.join(args)}){returns}"
    return line if len(line) < 90 else f"{name}(\n    " + ",\n    ".join(args) + f",\n){returns}"


def markdown(doc: str) -> str:
    """A docstring in Google style as Markdown: ``Args`` becomes a list, ``Shape`` a paragraph."""
    text = doc.replace("``", "`")
    out = []
    for part in re.split(r"\n(?=(?:Args|Shape|Returns):\n)", text):
        if m := re.match(r"(Args|Shape|Returns):\n(.*)", part, re.S):
            body = re.sub(r"^    ", "", m[2], flags=re.M)
            if m[1] == "Args":
                items = [" ".join(q.split()) for q in re.split(r"\n(?=\w+: )", body)]
                body = "\n".join(re.sub(r"^(\w+): ", r"- **`\1`**: ", q) for q in items)
            part = f"**{m[1].replace('Args', 'Arguments')}**\n\n{body}"
        out.append(part.strip())
    return "\n\n".join(out)


def main() -> None:
    page = ["---", "title: Reference", "description: Classes and functions of torch_harmonics_healpix", "---", ""]
    for file, names in OBJECTS.items():
        tree = ast.parse((SOURCE / file).read_text())
        found = {n.name: n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
        for name in names:
            node = found[name]
            methods: dict[str, ast.FunctionDef] = {}
            if isinstance(node, ast.ClassDef):
                # the constructor can be inherited from a class of the same file
                for c in [found[b.id] for b in node.bases if isinstance(b, ast.Name) and b.id in found] + [node]:
                    methods |= {n.name: n for n in c.body if isinstance(n, ast.FunctionDef)}
            page += [f"## {name}", "", "```python", signature(methods["__init__"] if methods else node, name), "```", ""]
            page += [markdown(ast.get_docstring(node) or ""), ""]
            for m in METHODS.get(name, []):
                page += [f"### {name}.{m}", "", "```python", signature(methods[m], m), "```", ""]
                page += [markdown(ast.get_docstring(methods[m]) or ""), ""]
    (ROOT / "src" / "content" / "docs" / "api.md").write_text("\n".join(page))


if __name__ == "__main__":
    main()
