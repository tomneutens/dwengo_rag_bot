"""Read the Dwengo content repositories into ``Document`` records.

Three kinds of document:

* ``object``   one learning object (Markdown + YAML front matter)
* ``path``     one learning path, as a card: description + ordered step titles
* ``notebook`` one Jupyter notebook from the PythonNotebooks repository
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import frontmatter

from .clean import clean_markdown
from .config import Settings

LOG = logging.getLogger(__name__)

_PLACEHOLDER_KEYWORDS = {"voorbeeld", "voorbeeld2", "example", "example2", "keyword1", "keyword2"}
_STEPS_LABEL = {
    "nl": "Stappen in dit leerpad",
    "en": "Steps in this learning path",
    "fr": "Étapes de ce parcours",
    "de": "Schritte in diesem Lernpfad",
}


@dataclass
class Document:
    id: str
    kind: str  # object | path | notebook
    hruid: str
    language: str
    title: str
    text: str
    description: str = ""
    keywords: list[str] = field(default_factory=list)
    target_ages: list[int] = field(default_factory=list)
    difficulty: int | None = None
    estimated_time: int | None = None  # minutes
    teacher_exclusive: bool = False
    content_type: str = ""
    # Learning paths this object is a step of: [{hruid, title, language}]
    paths: list[dict[str, str]] = field(default_factory=list)
    url: str = ""
    source_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------- repositories


def sync_repo(url: str, dest: Path) -> None:
    """Shallow-clone ``url`` into ``dest``, or fast-forward an existing clone."""
    if (dest / ".git").exists():
        LOG.info("Updating %s", dest)
        subprocess.run(["git", "-C", str(dest), "fetch", "--depth", "1", "origin"], check=True)
        subprocess.run(["git", "-C", str(dest), "reset", "--hard", "FETCH_HEAD"], check=True)
        return
    if dest.exists():
        shutil.rmtree(dest)
    LOG.info("Cloning %s into %s", url, dest)
    subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)


# ---------------------------------------------------------------- helpers


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_ages(value: Any) -> list[int]:
    if not isinstance(value, (list, tuple)):
        return []
    return sorted({a for a in (_as_int(v) for v in value) if a is not None})


def _as_keywords(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    return [str(k).strip() for k in value if str(k).strip() and str(k).strip().lower() not in _PLACEHOLDER_KEYWORDS]


def _version_key(value: Any) -> int:
    return _as_int(value) or 0


# ---------------------------------------------------------------- learning objects


def read_learning_objects(settings: Settings) -> dict[tuple[str, str], Document]:
    """All available learning objects, keyed by (hruid, language).

    When several files share an identity, the highest version wins, then the longest body.
    """
    root = settings.content_dir / "learning_objects"
    best: dict[tuple[str, str], tuple[tuple[int, int], Document]] = {}
    for sub in settings.object_dirs:
        base = root / sub
        if not base.is_dir():
            LOG.warning("Learning-object directory missing: %s", base)
            continue
        for path in sorted(base.rglob("*.md")):
            try:
                post = frontmatter.load(str(path))
            except Exception as exc:  # malformed YAML in one file must not stop the build
                LOG.warning("Could not parse %s: %s", path, exc)
                continue
            meta = post.metadata or {}
            hruid, language = meta.get("hruid"), meta.get("language")
            if not hruid or not language or meta.get("available") is False:
                continue
            language = str(language)
            text = clean_markdown(str(post.content), language)
            title = str(meta.get("title") or "").strip()
            description = str(meta.get("description") or "").strip()
            doc = Document(
                id=f"object:{hruid}:{language}",
                kind="object",
                hruid=str(hruid),
                language=language,
                title=title,
                text=text,
                description="" if description.lower() == title.lower() else description,
                keywords=_as_keywords(meta.get("keywords")),
                target_ages=_as_ages(meta.get("target_ages")),
                difficulty=_as_int(meta.get("difficulty")),
                estimated_time=_as_int(meta.get("estimated_time")),
                teacher_exclusive=meta.get("teacher_exclusive") is True,
                content_type=str(meta.get("content_type") or ""),
                source_path=str(path.relative_to(settings.content_dir)),
            )
            rank = (_version_key(meta.get("version")), len(text))
            key = (doc.hruid, language)
            if key not in best or rank > best[key][0]:
                best[key] = (rank, doc)
    return {key: doc for key, (_, doc) in best.items()}


# ---------------------------------------------------------------- learning paths


def read_learning_paths(settings: Settings) -> list[dict[str, Any]]:
    root = settings.content_dir / "learning_paths"
    paths: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for file in sorted(root.rglob("*.json")):
        rel = file.relative_to(root)
        if any(part in settings.excluded_path_dirs for part in rel.parts[:-1]):
            continue
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except Exception as exc:
            LOG.warning("Could not parse %s: %s", file, exc)
            continue
        if not (isinstance(data, dict) and data.get("hruid") and isinstance(data.get("nodes"), list)):
            continue
        key = (str(data["hruid"]), str(data.get("language") or settings.default_language))
        if key in seen:
            LOG.warning("Duplicate learning path %s in %s; keeping the first", key, file)
            continue
        seen.add(key)
        data.pop("image", None)  # base64 cover image
        data["_file"] = str(file.relative_to(settings.content_dir))
        paths.append(data)
    return paths


def _ordered_nodes(path: dict[str, Any]) -> list[dict[str, Any]]:
    """Nodes in learner order: follow default transitions from the start node."""
    nodes = [n for n in path.get("nodes", []) if isinstance(n, dict) and n.get("learningobject_hruid")]
    by_id = {n["learningobject_hruid"]: n for n in nodes}
    start = next((n for n in nodes if n.get("start_node")), nodes[0] if nodes else None)
    ordered: list[dict[str, Any]] = []
    seen: set[str] = set()
    cur = start
    while cur is not None and cur["learningobject_hruid"] not in seen:
        ordered.append(cur)
        seen.add(cur["learningobject_hruid"])
        transitions = [t for t in cur.get("transitions") or [] if isinstance(t, dict)]
        nxt = next((t for t in transitions if t.get("default")), transitions[0] if transitions else None)
        target = (nxt or {}).get("next")
        target_id = target.get("hruid") if isinstance(target, dict) else target
        cur = by_id.get(target_id) if target_id else None
    ordered.extend(n for n in nodes if n["learningobject_hruid"] not in seen)  # branches
    return ordered


def build_path_documents(
    paths: list[dict[str, Any]], objects: dict[tuple[str, str], Document], settings: Settings
) -> list[Document]:
    """Create one card per learning path and attach path membership + URL to its objects."""
    docs: list[Document] = []
    for path in paths:
        hruid = str(path["hruid"])
        language = str(path.get("language") or settings.default_language)
        title = str(path.get("title") or hruid).strip()
        description = clean_markdown(str(path.get("description") or ""), language)
        url = settings.path_url.format(hruid=hruid, language=language)

        steps: list[Document] = []
        for node in _ordered_nodes(path):
            obj = objects.get((str(node["learningobject_hruid"]), str(node.get("language") or language)))
            if obj is None:
                continue
            steps.append(obj)
            ref = {"hruid": hruid, "title": title, "language": language}
            if ref not in obj.paths:
                obj.paths.append(ref)
            if not obj.url or (language == obj.language and f"language={obj.language}" not in obj.url):
                obj.url = url
        if not steps:
            LOG.warning("Learning path %s (%s) has no resolvable objects; skipped", hruid, language)
            continue

        ages = sorted({a for s in steps for a in s.target_ages})
        minutes = sum(s.estimated_time or 0 for s in steps)
        step_lines = "\n".join(f"{i}. {s.title}" for i, s in enumerate(steps, 1) if s.title)
        label = _STEPS_LABEL.get(language, _STEPS_LABEL["nl"])
        docs.append(
            Document(
                id=f"path:{hruid}:{language}",
                kind="path",
                hruid=hruid,
                language=language,
                title=title,
                text=f"{description}\n\n{label}:\n{step_lines}".strip(),
                description=description,
                keywords=sorted({k for s in steps for k in s.keywords})[:25],
                target_ages=ages,
                estimated_time=minutes or None,
                teacher_exclusive=all(s.teacher_exclusive for s in steps),
                content_type="learning-path",
                url=url,
                source_path=path["_file"],
            )
        )
    return docs


# ---------------------------------------------------------------- notebooks


def _notebook_language(key: str, base_path: str | None, rel: str) -> str:
    for lang in ("en", "fr", "de"):
        if key.endswith(f"_{lang}") or rel.startswith(f"{lang}/") or (base_path or "").startswith(f"{lang}/"):
            return lang
    return "nl"


def _drop_heavy(obj: dict[str, Any]) -> dict[str, Any]:
    """json object hook: keep only cell type + source, drop outputs and attachments early."""
    if "cell_type" in obj:
        return {"cell_type": obj.get("cell_type"), "source": obj.get("source", [])}
    obj.pop("outputs", None)
    obj.pop("attachments", None)
    return obj


def notebook_text(path: Path, language: str) -> str:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh, object_hook=_drop_heavy)
    parts: list[str] = []
    for cell in data.get("cells", []):
        src = cell.get("source", [])
        src = "".join(src) if isinstance(src, list) else str(src)
        if not src.strip():
            continue
        if cell.get("cell_type") == "markdown":
            cleaned = clean_markdown(src, language)
            if cleaned:
                parts.append(cleaned)
        elif cell.get("cell_type") == "code":
            parts.append(f"```python\n{src.strip()}\n```")
    return "\n\n".join(parts)


def read_notebooks(settings: Settings) -> list[Document]:
    """Notebooks listed in PythonNotebooks.json; the entry key is the id used in the KIKS link."""
    root = settings.notebooks_dir
    index_file = root / "PythonNotebooks.json"
    if not index_file.exists():
        LOG.warning("Notebook index not found at %s; skipping notebooks", index_file)
        return []
    entries = json.loads(index_file.read_text(encoding="utf-8"))
    docs: list[Document] = []
    for key, entry in entries.items():
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("Name") or key).strip()
        description = str(entry.get("Description") or "").strip()
        files = [f for f in entry.get("Files", []) if isinstance(f, str) and f.endswith(".ipynb")]
        for rel in files:
            path = root / rel
            if not path.is_file():
                LOG.warning("Listed notebook not found: %s (entry %s)", path, key)
                continue
            if path.stat().st_size > settings.notebook_max_bytes:
                LOG.warning("Skipping very large notebook: %s", path)
                continue
            language = _notebook_language(key, entry.get("BasePath"), rel)
            try:
                text = notebook_text(path, language)
            except Exception as exc:
                LOG.warning("Could not parse notebook %s: %s", path, exc)
                continue
            if len(text) < settings.min_object_chars:
                continue
            stem = path.stem.replace("_", " ")
            docs.append(
                Document(
                    id=f"notebook:{key}:{rel}",
                    kind="notebook",
                    hruid=str(key),
                    language=language,
                    title=name if len(files) == 1 else f"{name}: {stem}",
                    text=text,
                    description="" if description.lower() == name.lower() else description,
                    content_type="notebook",
                    url=settings.notebook_url.format(id=key),
                    source_path=rel,
                )
            )
    return docs


# ---------------------------------------------------------------- everything


def load_documents(settings: Settings) -> list[Document]:
    if settings.sync_repos:
        sync_repo(settings.content_repo_url, settings.content_dir)
        sync_repo(settings.notebooks_repo_url, settings.notebooks_dir)

    objects = read_learning_objects(settings)
    paths = read_learning_paths(settings)
    path_docs = build_path_documents(paths, objects, settings)

    object_docs = [
        doc
        for doc in objects.values()
        if len(doc.text) >= settings.min_object_chars and (doc.paths or settings.include_orphan_objects)
    ]
    notebooks = read_notebooks(settings)
    LOG.info(
        "Loaded %d objects (of %d parsed), %d learning paths, %d notebooks",
        len(object_docs), len(objects), len(path_docs), len(notebooks),
    )
    unique: dict[str, Document] = {}
    for doc in path_docs + object_docs + notebooks:
        unique.setdefault(doc.id, doc)  # a notebook can be listed twice in one entry
    return list(unique.values())
