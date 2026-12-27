"""Versioned prompts and an append-only run registry.

Why: a prompt change is a code change. Every eval run records the exact prompt versions (and their content hash),
model and metrics it used, so a regression can be traced to the change that caused it.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from string import Template

import yaml

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "prompts"


@dataclass(frozen=True)
class Prompt:
    name: str
    version: int
    system: str
    template: str

    @property
    def digest(self) -> str:
        return hashlib.sha256((self.system + "\x00" + self.template).encode()).hexdigest()[:12]

    @property
    def ref(self) -> str:
        return f"{self.name}@v{self.version}:{self.digest}"

    def render(self, **variables) -> list[dict]:
        user = Template(self.template).safe_substitute(**{k: str(v) for k, v in variables.items()})
        return [{"role": "system", "content": self.system.strip()}, {"role": "user", "content": user.strip("\n")}]


class PromptRegistry:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root else DEFAULT_ROOT

    def versions(self, name: str) -> list[int]:
        d = self.root / name
        found = [int(m.group(1)) for p in d.glob("v*.yaml") if (m := re.fullmatch(r"v(\d+)\.yaml", p.name))]
        return sorted(found)

    def get(self, name: str, version: int | str = "latest") -> Prompt:
        vs = self.versions(name)
        if not vs:
            raise KeyError(f"no prompt named {name!r} in {self.root}")
        v = vs[-1] if version == "latest" else int(str(version).lstrip("v"))
        if v not in vs:
            raise KeyError(f"prompt {name!r} has no version v{v} (have {vs})")
        data = yaml.safe_load((self.root / name / f"v{v}.yaml").read_text(encoding="utf-8"))
        return Prompt(name, v, data["system"].strip(), data["template"])

    def render(self, name: str, version: int | str = "latest", **variables) -> tuple[list[dict], Prompt]:
        p = self.get(name, version)
        return p.render(**variables), p

    def register(self, name: str, system: str, template: str) -> Prompt:
        """Write the next version of a prompt. Existing versions are never modified."""
        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        nxt = (self.versions(name) or [0])[-1] + 1
        (d / f"v{nxt}.yaml").write_text(yaml.safe_dump({"system": system, "template": template}), encoding="utf-8")
        return self.get(name, nxt)


class RunRegistry:
    """Append-only JSONL of eval runs."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def record(self, *, metrics: dict, prompts: dict, model: str, config: dict | None = None, tag: str = "") -> dict:
        run = {
            "run_id": uuid.uuid4().hex[:10], "ts": time.time(), "tag": tag, "model": model,
            "prompts": prompts, "config": config or {}, "metrics": metrics,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(run) + "\n")
        return run

    def all(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def latest(self, tag: str | None = None) -> dict | None:
        runs = [r for r in self.all() if tag is None or r["tag"] == tag]
        return runs[-1] if runs else None
