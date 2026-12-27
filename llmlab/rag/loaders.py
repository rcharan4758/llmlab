from __future__ import annotations

import re
from pathlib import Path

from .chunking import Document

_FRONT = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)


def load_corpus(directory: str | Path) -> list[Document]:
    """Load *.md / *.txt files. Optional front matter: ``title:`` and ``acl: a, b`` (default acl is ``all``)."""
    docs = []
    for path in sorted(Path(directory).glob("*")):
        if path.suffix not in {".md", ".txt"}:
            continue
        raw = path.read_text(encoding="utf-8")
        meta: dict[str, str] = {}
        if m := _FRONT.match(raw):
            for line in m.group(1).splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            raw = raw[m.end():]
        acl = tuple(a.strip() for a in meta.get("acl", "all").split(",") if a.strip()) or ("all",)
        docs.append(Document(path.stem, meta.get("title", path.stem.replace("_", " ")), raw, acl))
    return docs
