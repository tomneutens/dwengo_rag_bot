"""Turn Dwengo learning-object bodies (Markdown with a lot of embedded HTML) into clean Markdown.

Code is protected throughout: fenced blocks and inline code are lifted out before the HTML
parser sees the text, because ``#include <Wire.h>`` would otherwise be read as a tag.
"""

from __future__ import annotations

import re
import textwrap

from bs4 import BeautifulSoup, NavigableString
from markdownify import MarkdownConverter

_PH_CODE = "⟦C{}⟧"
_PH_CODE_RE = re.compile(r"⟦C(\d+)⟧")
_PH_PARA = "⟦P⟧"

_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>\n]*>")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*([\w+#.-]*)")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_REL_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\((?!https?://|mailto:)[^)]*\)")
_PRE_RE = re.compile(r"<pre\b.*?</pre\s*>", re.S | re.I)
_PRE_STRAY_LT_RE = re.compile(r"<(?!/?(?:pre|code|span|br|b|i|em|strong)\b)", re.I)
_FILENAME_RE = re.compile(r"^[\w .()-]+\.(png|jpe?g|gif|svg|webp)$", re.I)

# Labels for the Dwengo content boxes, so their role survives the conversion.
_BOX_LABELS = {
    "assignment": {"nl": "Opdracht", "en": "Assignment", "fr": "Exercice", "de": "Aufgabe"},
    "sideinfo": {"nl": "Extra info", "en": "Side note", "fr": "Info", "de": "Info"},
    "important": {"nl": "Belangrijk", "en": "Important", "fr": "Important", "de": "Wichtig"},
}
_IMAGE_LABEL = {"nl": "Afbeelding", "en": "Image", "fr": "Image", "de": "Bild"}


def _image_text(alt: str, language: str) -> str:
    alt = (alt or "").strip()
    if len(alt) < 4 or _FILENAME_RE.match(alt):
        return ""
    return f"[{_IMAGE_LABEL.get(language, 'Afbeelding')}: {alt}]"


def _tidy_code(code: str) -> str:
    lines = textwrap.dedent(code.replace("\t", "    ")).split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(line.rstrip() for line in lines)


def _lift_code(text: str, store: list[str]) -> str:
    """Replace fenced blocks and inline code spans with placeholders."""
    out: list[str] = []
    fence: str | None = None
    lang = ""
    buf: list[str] = []
    for line in text.split("\n"):
        if fence is None:
            m = _FENCE_OPEN_RE.match(line)
            if m:
                fence, lang, buf = m.group(1)[0] * 3, m.group(2), []
            else:
                out.append(line)
        elif line.strip().startswith(fence):
            store.append(f"```{lang}\n{_tidy_code(chr(10).join(buf))}\n```")
            out.append("")
            out.append(_PH_CODE.format(len(store) - 1))
            out.append("")
            fence = None
        else:
            buf.append(line)
    if fence is not None:  # unclosed fence: treat the rest as code
        store.append(f"```{lang}\n{_tidy_code(chr(10).join(buf))}\n```")
        out.extend(["", _PH_CODE.format(len(store) - 1), ""])

    def inline(m: re.Match[str]) -> str:
        store.append(m.group(0))
        return _PH_CODE.format(len(store) - 1)

    return _INLINE_CODE_RE.sub(inline, "\n".join(out))


def _code_language(pre) -> str:
    for el in (pre, pre.find("code")):
        if el is None:
            continue
        for cls in el.get("class") or []:
            if cls.startswith("language-"):
                return cls[len("language-"):]
    return ""


class _Converter(MarkdownConverter):
    def convert_pre(self, el, text, *args, **kwargs):
        code = _tidy_code(el.get_text().replace(_PH_PARA, ""))
        if not code:
            return ""
        return f"\n\n```{_code_language(el)}\n{code}\n```\n\n"


def _html_to_markdown(text: str, language: str) -> str:
    # Unescaped "<" inside <pre> (e.g. "#include <Wire.h>") would be swallowed as a tag.
    text = _PRE_RE.sub(lambda m: _PRE_STRAY_LT_RE.sub("&lt;", m.group(0)), text)
    # markdownify collapses blank lines in loose text; keep paragraph breaks explicit.
    text = re.sub(r"\n[ \t]*\n+", f"\n{_PH_PARA}\n", text)

    soup = BeautifulSoup(text, "html.parser")
    for el in soup.find_all(["script", "style"]):
        el.decompose()
    for img in soup.find_all("img"):
        img.replace_with(NavigableString(_image_text(img.get("alt") or img.get("title") or "", language)))
    for frame in soup.find_all(["iframe", "video", "audio", "embed", "object"]):
        src = frame.get("src") or ""
        frame.replace_with(NavigableString(f"[Video: {src}]" if src.startswith("http") else ""))
    for box, labels in _BOX_LABELS.items():
        for div in soup.find_all("div", class_=box):
            title = div.find(["h1", "h2", "h3"], class_="title")
            label = labels.get(language, labels["nl"])
            if title is not None:
                if title.get_text(strip=True):
                    title.insert(0, NavigableString(f"{label}: "))
                else:
                    title.string = label
            else:
                div.insert(0, NavigableString(f"**{label}:** "))

    converter = _Converter(
        heading_style="ATX",
        bullets="-",
        escape_asterisks=False,
        escape_underscores=False,
        escape_misc=False,
    )
    md = converter.convert_soup(soup)
    return re.sub(rf"\s*{_PH_PARA}\s*", "\n\n", md)


def clean_markdown(text: str, language: str = "nl") -> str:
    """Return clean Markdown: no HTML, no images, code blocks intact and dedented."""
    if not text or not text.strip():
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    store: list[str] = []
    text = _lift_code(text, store)

    if _HTML_TAG_RE.search(text):
        text = _html_to_markdown(text, language)

    text = _MD_IMAGE_RE.sub(lambda m: _image_text(m.group(1), language), text)
    text = _REL_LINK_RE.sub(r"\1", text)

    # Restore code; twice, because an inline span can sit inside restored text.
    for _ in range(2):
        text = _PH_CODE_RE.sub(lambda m: store[int(m.group(1))], text)

    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
