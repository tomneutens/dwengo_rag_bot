from dwengo_rag.chunk import approx_tokens, chunk_document, split_text
from dwengo_rag.clean import clean_markdown
from dwengo_rag.index import BM25, build_index, load_current_index, publish_index, tokenize
from dwengo_rag.ingest import load_documents
from dwengo_rag.retrieve import Retriever

from conftest import FUNCTIES


def body(text: str) -> str:
    return text.split("---", 2)[2]


# ---------------------------------------------------------------- clean


def test_clean_removes_html_and_keeps_code():
    md = clean_markdown(body(FUNCTIES))
    assert "<div" not in md and "<pre" not in md and "<code" not in md and "<img" not in md
    assert "`digitalWrite(13, HIGH)`" in md
    # HTML <pre> became a fenced block with its language, dedented
    assert "```cpp\nvoid knipperLed13(){\n    digitalWrite(13, HIGH);\n}\n```" in md
    # the fenced block survived the HTML parser, angle brackets and all
    assert "```cpp\n#include <Wire.h>\n#include <Dwenguino.h>\n\nvoid setup() { initDwenguino(); }\n```" in md
    assert "Extra info: Bibliotheken" in md
    assert "[Afbeelding: Schema van de Dwenguino]" in md
    assert "`#include`" in md
    assert md.count("```") % 2 == 0


def test_clean_unescaped_include_inside_pre():
    md = clean_markdown("<pre><code class=\"language-cpp\">#include <Wire.h>\nint x = a < b;</code></pre>")
    assert "#include <Wire.h>" in md and "int x = a < b;" in md


def test_clean_plain_markdown_untouched_and_images_dropped():
    md = clean_markdown("# Titel\n\nEen *alinea*.\n\n![](plaatje.png)\n\n![logo.png](x.png)\n\n- a\n- b\n\n[zie hier](./ander.md) en [site](https://dwengo.org)")
    assert md == "# Titel\n\nEen *alinea*.\n\n- a\n- b\n\nzie hier en [site](https://dwengo.org)"


def test_clean_keeps_paragraph_breaks_around_html():
    md = clean_markdown("Eerste alinea.\n\n<p>Tweede <b>alinea</b>.</p>\n\nDerde alinea.")
    assert [p for p in md.split("\n\n")] == ["Eerste alinea.", "Tweede **alinea**.", "Derde alinea."]


# ---------------------------------------------------------------- ingest


def test_ingest_selects_the_right_documents(content):
    docs = {d.id: d for d in load_documents(content)}
    assert set(docs) == {
        "path:lp_basis:nl", "path:lp_basis:en",
        "object:lo_functies:nl", "object:lo_sonar:nl", "object:lo_sonar:en", "object:lo_oplossingen:nl",
        "notebook:1000:Wiskunde/0100_Pythagoras.ipynb",
    }  # no old/, unavailable, placeholder or orphan objects; duplicate notebook listed once


def test_ingest_orphans_can_be_included(content):
    ids = {d.id for d in load_documents(content.model_copy(update={"include_orphan_objects": True}))}
    assert "object:lo_wees:nl" in ids and "object:lo_weg:nl" not in ids and "object:lo_oud:nl" not in ids


def test_ingest_metadata_paths_and_links(content):
    docs = {d.id: d for d in load_documents(content)}
    functies = docs["object:lo_functies:nl"]
    assert functies.keywords == ["programmeren", "functies"]  # placeholder keyword dropped
    assert functies.paths == [{"hruid": "lp_basis", "title": "Basis programmeren", "language": "nl"}]
    assert functies.url == "https://dwengo.org/learning-path.html?hruid=lp_basis&language=nl"
    assert docs["object:lo_sonar:en"].url.endswith("hruid=lp_basis&language=en")
    assert docs["object:lo_oplossingen:nl"].teacher_exclusive and not functies.teacher_exclusive

    path = docs["path:lp_basis:nl"]
    assert path.text.endswith("Stappen in dit leerpad:\n1. Functies\n2. Sonarsensor\n3. Oplossingen voor de leerkracht\n4. In opbouw")
    assert path.target_ages == [14, 15, 16] and path.estimated_time == 25 and not path.teacher_exclusive
    assert "AAAA" not in path.text


def test_ingest_notebook(content):
    nb = {d.id: d for d in load_documents(content)}["notebook:1000:Wiskunde/0100_Pythagoras.ipynb"]
    assert nb.title == "Pythagoras: 0100 Pythagoras" and nb.language == "nl"
    assert nb.url == "https://kiks.ilabt.imec.be/hub/tmplogin?id=1000"
    assert "```python\nimport math\nc = math.sqrt(3**2 + 4**2)\n```" in nb.text
    assert "BBBB" not in nb.text


# ---------------------------------------------------------------- chunk


def test_short_document_is_one_chunk(content):
    doc = next(d for d in load_documents(content) if d.id == "object:lo_functies:nl")
    chunks = chunk_document(doc, 800, 550)
    assert len(chunks) == 1 and chunks[0]["text"] == doc.text
    header = chunks[0]["search_text"].split("\n\n")[0]
    assert header == "Leerpad: Basis programmeren\nTitel: Functies\nBeschrijving: Wat is een functie en waarvoor wordt die gebruikt.\nTrefwoorden: programmeren, functies"


def test_long_document_splits_on_structure_without_cutting_code():
    code = "```python\n" + "\n".join(f"waarde_{i} = bereken({i})" for i in range(40)) + "\n```"
    sections = [f"## Deel {i}\n\n" + ("Dit is een zin over onderwerp %d. " % i) * 40 + f"\n\n{code}" for i in range(6)]
    text = "# Titel\n\nInleiding.\n\n" + "\n\n".join(sections)
    chunks = split_text(text, max_tokens=400, target_tokens=250)
    assert len(chunks) > 3
    for section, chunk in chunks:
        assert chunk.count("```") % 2 == 0, "a code block was cut"
        assert approx_tokens(chunk) <= 400 + 60
        assert not chunk.rstrip().split("\n")[-1].startswith("#"), "heading left dangling at the end"
    assert "\n".join(c for _, c in chunks).count("waarde_39 = bereken(39)") == 6
    assert [s for s, _ in chunks][-1] == "Deel 5"
    # nothing lost
    words = lambda t: t.split()
    assert words("\n\n".join(c for _, c in chunks)) == words(text)


def test_oversized_code_block_is_split_into_fenced_pieces():
    text = "# Code\n\n```python\n" + "\n".join(f"regel_{i} = {i}" for i in range(600)) + "\n```"
    chunks = split_text(text, max_tokens=300, target_tokens=200)
    assert len(chunks) > 2
    assert all(c.count("```") % 2 == 0 for _, c in chunks)
    joined = "\n".join(c for _, c in chunks)
    assert all(f"regel_{i} = {i}" in joined for i in (0, 299, 599))


# ---------------------------------------------------------------- index + retrieve


def test_tokenize_stems_and_splits_identifiers():
    tokens = tokenize("Functies digitalWrite ping_cm LED13", "nl")
    assert tokens[0] == "functie" and tokens[-3:] == ["ping", "cm", "led13"]
    assert {"digital", "write"} <= set(tokens)  # parts of the camelCase identifier
    assert tokenize("digitalWrite", "nl")[0] == tokenize("digitalwrite", "nl")[0]  # and the whole name
    assert tokenize("functie", "nl") == tokenize("functies", "nl")
    assert tokenize("Hoe werkt de sonarsensor", "nl", drop_stopwords=True) == tokenize("werkt sonarsensor", "nl")


def test_bm25_prefers_the_matching_document():
    bm25 = BM25([["sonar", "afstand", "meten"], ["led", "knipperen"], ["led", "sonar"]])
    scores = bm25.scores(["afstand"])
    assert scores.argmax() == 0 and scores[1] == 0


def test_index_roundtrip_and_atomic_publish(content):
    index = build_index(content)
    first = publish_index(index, content.index_dir)
    assert (content.index_dir / "current").resolve() == first.resolve()
    loaded = load_current_index(content)
    assert loaded.manifest["documents"] == 7 and len(loaded.chunks) == len(index.chunks)
    assert loaded.manifest["by_kind"] == {"path": 2, "object": 4, "notebook": 1}
    index.manifest["version"] += "-b"
    second = publish_index(index, content.index_dir)
    assert (content.index_dir / "current").resolve() == second.resolve() and first.exists()


def test_retrieval_respects_role_and_language(content):
    retriever = Retriever(build_index(content), content)
    q = "oplossing oefening sonarsensor afstand"

    student = retriever.search(q, "nl", "student")
    assert student.hits and student.hits[0].doc["id"] == "object:lo_sonar:nl"
    assert all(not h.doc["teacher_exclusive"] and h.doc["language"] == "nl" for h in student.hits)

    teacher = retriever.search(q, "nl", "teacher")
    assert "object:lo_oplossingen:nl" in [h.doc["id"] for h in teacher.hits]

    english = retriever.search("how do I read the distance with the sonar sensor", "en", "student")
    assert english.hits[0].doc["id"] == "object:lo_sonar:en"
    assert len({h.doc["id"] for h in english.hits}) == len(english.hits)

    assert retriever.search("xyzzy qwrtp", "nl", "student").hits == []


def test_retrieval_falls_back_to_dutch_when_language_has_nothing(content):
    result = Retriever(build_index(content), content).search("Pythagoras", "en", "student")
    assert result.languages == ["en", "nl"]
    assert result.hits[0].doc["kind"] == "notebook"


# ---------------------------------------------------------------- dense + rerank (stand-in models)


class FakeEncoder:
    """Bag-of-words vectors over a tiny vocabulary: enough to exercise the dense code path."""

    VOCAB = ["sonar", "afstand", "distance", "functie", "pythagoras", "driehoek", "oplossing", "leerpad"]

    def _vec(self, text):
        import numpy as np

        v = np.array([text.lower().count(w) for w in self.VOCAB], dtype=np.float32) + 1e-3
        return v / np.linalg.norm(v)

    def encode_documents(self, texts):
        import numpy as np

        return np.stack([self._vec(t) for t in texts])

    def encode_query(self, query):
        return self._vec(query)


class FakeReranker:
    def score(self, query, passages):
        import numpy as np

        words = [w for w in query.lower().split() if len(w) > 3]
        return np.array([sum(w in p.lower() for w in words) / max(len(words), 1) for p in passages], dtype=np.float32)


def test_dense_and_rerank_pipeline(content):
    settings = content.model_copy(update={"dense_enabled": True, "rerank_enabled": True, "min_rerank_score": 0.5})
    index = build_index(settings, encoder=FakeEncoder())
    assert index.dense.shape == (len(index.chunks), 8) and index.manifest["embed_model"] == settings.embed_model
    publish_index(index, settings.index_dir)
    index = load_current_index(settings)
    retriever = Retriever(index, settings, FakeEncoder(), FakeReranker())

    # "afstandsmeting" shares no stemmed token with the documents; the dense side finds it
    lexical_only = Retriever(index, settings, None, None)._candidates("afstandsbepaling sonarmodule", "nl", "student")
    assert lexical_only == {}
    good = retriever.search("sonarsensor afstand meten", "nl", "student")
    assert good.confident and good.hits[0].doc["id"] == "object:lo_sonar:nl" and good.best_score >= 0.5
    assert all(not h.doc["teacher_exclusive"] for h in good.hits)

    # weak match: results exist but the reranker score is below the threshold
    weak = retriever.search("spaghetti bolognese recept afstand", "nl", "student")
    assert weak.hits and not weak.confident


def test_index_built_with_another_embedding_model_is_refused(content):
    settings = content.model_copy(update={"dense_enabled": True})
    publish_index(build_index(settings, encoder=FakeEncoder()), settings.index_dir)
    import pytest

    with pytest.raises(ValueError, match="RAG_EMBED_MODEL"):
        load_current_index(settings.model_copy(update={"embed_model": "een/ander-model"}))
    assert load_current_index(settings.model_copy(update={"embed_model": "een/ander-model", "dense_enabled": False}))


def test_long_document_passes_only_the_relevant_part(content):
    from dwengo_rag.ingest import Document

    filler = "\n\n".join(f"## Deel {i}\n\n" + f"Algemene uitleg nummer {i} over microcontrollers. " * 60 for i in range(8))
    doc = Document(id="object:lang:nl", kind="object", hruid="lang", language="nl", title="Lang document",
                   text=filler + "\n\n## Zoemer\n\n" + "De zoemer maakt geluid met de functie tone. " * 30,
                   paths=[{"hruid": "lp", "title": "Pad", "language": "nl"}])
    settings = content.model_copy(update={"doc_token_budget": 900})
    index = build_index(settings, documents=[doc])
    assert len(index.chunks) > 4
    hit = Retriever(index, settings).search("zoemer tone geluid", "nl", "student").hits[0]
    assert hit.partial and "zoemer maakt geluid" in hit.text and hit.section == "Zoemer"
    assert approx_tokens(hit.text) <= 900 and "Deel 0" not in hit.text
