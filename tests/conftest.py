"""A miniature content tree with the features the real repositories have."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dwengo_rag.config import Settings

FUNCTIES = '''---
hruid: lo_functies
version: 1
language: nl
title: "Functies"
description: "Wat is een functie en waarvoor wordt die gebruikt."
keywords: ["programmeren", "functies", "voorbeeld"]
content_type: text/markdown
available: true
target_ages: [14, 15, 16]
estimated_time: 10
teacher_exclusive: false
---

# Functies

Je schreef al een waarde naar een pin met <code class="language-cpp">digitalWrite(13, HIGH)</code>.

<pre>
<code class="language-cpp">
    void knipperLed13(){
        digitalWrite(13, HIGH);
    }
</code>
</pre>

```cpp
        #include <Wire.h>
        #include <Dwenguino.h>

        void setup() { initDwenguino(); }
```

<div class="dwengo-content sideinfo">
    <h2 class="title">Bibliotheken</h2>
    <div class="content">
        Met <code>#include</code> laad je een bibliotheek in. <img src="./img/x.png" alt="Schema van de Dwenguino">
    </div>
</div>
'''


def _object(hruid: str, title: str, body: str, language: str = "nl", **meta) -> str:
    front = {"hruid": hruid, "version": 1, "language": language, "title": title, "content_type": "text/markdown", **meta}
    lines = "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in front.items())
    return f"---\n{lines}\n---\n{body}\n"


@pytest.fixture
def content(tmp_path: Path) -> Settings:
    repo = tmp_path / "learning_content"
    nl = repo / "learning_objects" / "nederlands"
    files = {
        nl / "pc" / "0120_functies" / "index.md": FUNCTIES,
        nl / "pc" / "0130_sonar" / "index.md": _object(
            "lo_sonar", "Sonarsensor",
            "# Sonarsensor\n\nDe sonarsensor meet de afstand tot een voorwerp met ultrasoon geluid. "
            "Gebruik `ping_cm()` om de afstand in centimeter uit te lezen.",
            target_ages=[14, 15], estimated_time=15),
        nl / "pc" / "0900_oplossingen" / "index.md": _object(
            "lo_oplossingen", "Oplossingen voor de leerkracht",
            "# Oplossingen\n\nDe oplossing van de oefening met de sonarsensor: lees de afstand uit en toon ze op het lcd-scherm.",
            teacher_exclusive=True),
        nl / "pc" / "0999_wip" / "index.md": _object("lo_wip", "In opbouw", "Leerobject in ontwikkeling."),
        nl / "pc" / "0998_weg" / "index.md": _object(
            "lo_weg", "Niet beschikbaar", "# Weg\n\n" + "Deze tekst over de sonarsensor mag niet verschijnen. " * 5, available=False),
        nl / "pc" / "0997_wees" / "index.md": _object(
            "lo_wees", "Zonder leerpad", "# Wees\n\n" + "Dit leerobject over de sonarsensor hoort bij geen enkel leerpad. " * 4),
        repo / "learning_objects" / "english" / "pc" / "0130_sonar" / "index.md": _object(
            "lo_sonar", "Sonar sensor",
            "# Sonar sensor\n\nThe sonar sensor measures the distance to an object using ultrasonic sound. "
            "Use `ping_cm()` to read the distance in centimetres.", language="en"),
        repo / "learning_objects" / "old" / "x" / "index.md": _object(
            "lo_oud", "Oud", "# Oud\n\n" + "Verouderde uitleg over de sonarsensor. " * 6),
    }
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def node(hruid: str, language: str, nxt: str | None = None, start: bool = False) -> dict:
        n: dict = {"learningobject_hruid": hruid, "version": "1", "language": language}
        if start:
            n["start_node"] = True
        if nxt:
            n["transitions"] = [{"default": True, "next": {"hruid": nxt, "version": "1", "language": language}}]
        return n

    paths = {
        "nederlands/basis.json": {
            "hruid": "lp_basis", "language": "nl", "title": "Basis programmeren", "image": "AAAA" * 100,
            "description": "Leer de basisprincipes van programmeren met de microcontroller.",
            # deliberately out of order: the card must follow the transitions
            "nodes": [node("lo_oplossingen", "nl"), node("lo_sonar", "nl", "lo_oplossingen"),
                      node("lo_functies", "nl", "lo_sonar", start=True), node("lo_wip", "nl")],
        },
        "english/basics.json": {
            "hruid": "lp_basis", "language": "en", "title": "Programming basics",
            "description": "Learn the basics of programming a microcontroller.",
            "nodes": [node("lo_sonar", "en", start=True)],
        },
        "old/oud.json": {"hruid": "lp_oud", "language": "nl", "title": "Oud", "description": "", "nodes": [node("lo_oud", "nl", start=True)]},
    }
    for rel, data in paths.items():
        file = repo / "learning_paths" / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(data), encoding="utf-8")

    nb = tmp_path / "python_notebooks"
    (nb / "Wiskunde").mkdir(parents=True)
    notebook = {"cells": [
        {"cell_type": "markdown", "source": ["# Stelling van Pythagoras\n", "Bereken de schuine zijde van een rechthoekige driehoek."],
         "attachments": {"a.png": {"image/png": "AAAA"}}},
        {"cell_type": "code", "source": "import math\nc = math.sqrt(3**2 + 4**2)", "outputs": [{"data": {"image/png": "B" * 5000}}]},
    ]}
    (nb / "Wiskunde" / "0100_Pythagoras.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
    (nb / "PythonNotebooks.json").write_text(json.dumps({
        "1000": {"Name": "Pythagoras", "Description": "Functies en de stelling van Pythagoras",
                 "Files": ["Wiskunde/0100_Pythagoras.ipynb", "Wiskunde/0100_Pythagoras.ipynb", "Wiskunde/img.png", "Wiskunde/ontbreekt.ipynb"]},
    }), encoding="utf-8")

    return Settings(
        _env_file=None, content_dir=repo, notebooks_dir=nb, index_dir=tmp_path / "index", log_dir=tmp_path / "logs",
        dense_enabled=False, rerank_enabled=False, rate_limit_per_minute=0,
    )
