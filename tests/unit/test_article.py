"""Manuscripts as configurations: facts, rendering, word and figure counts, Article builds."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from trajflow.experiments import (
    Article,
    Fact,
    Facts,
    check_limits,
    figure_count,
    placeholders,
    render,
    word_count,
)


def _facts() -> Facts:
    f = Facts()
    f.add("n", 1234, "test")
    f.add("share", 0.2567, "test", ".1%")
    f.add("name", "a_b & c", "test")
    f.add("url", "https://x.org/a_b", "test", raw=True)
    return f


def test_fact_formatting_defaults() -> None:
    assert Fact("a", 1234567, "s").text() == "1,234,567"
    assert Fact("a", 3.14159, "s").text() == "3.14"
    assert Fact("a", True, "s").text() == "True"
    assert Fact("a", 0.5, "s", ".0%").text() == "50%"
    assert Fact("a", 0.5, "s", ".0%").text(".2f") == "0.50"


def test_facts_refuse_duplicates_bad_names_missing_source_and_non_json() -> None:
    f = _facts()
    with pytest.raises(ValueError, match="already defined"):
        f.add("n", 1, "other")
    with pytest.raises(ValueError, match="invalid fact name"):
        f.add("1x", 1, "s")
    with pytest.raises(ValueError, match="no source"):
        f.add("x", 1, " ")
    with pytest.raises(TypeError, match="JSON"):
        f.add("y", object(), "s")
    f.add("z", np.float64(2.5), "numpy")
    assert type(f["z"].value) is float


def test_facts_roundtrip(tmp_path: Path) -> None:
    f = _facts()
    g = Facts.load(f.save(tmp_path / "facts.json"))
    assert g.names() == f.names()
    assert g["url"].raw and g["share"].fmt == ".1%"
    assert f.describe() == {"n_facts": 4, "sources": ["test"]}
    other = Facts([Fact("m", 1, "x")])
    f.update(other)
    assert "m" in f and len(f) == 5


def test_render_latex_escapes_and_reports_unused() -> None:
    r = render("We ran <<n>> cells (<< share >>), <<name>>, \\url{<<url>>}, <<n:.2e>>.",
               _facts())
    assert r.text == (r"We ran 1,234 cells (25.7\%), a\_b \& c, \url{https://x.org/a_b}, "
                      "1.23e+03.")
    assert r.used == ["n", "share", "name", "url"]
    assert r.unused == []
    assert placeholders("<<a>> <<b:.1f>> <<a>>") == ["a", "b"]


def test_render_refuses_missing_and_keeps_markdown_text() -> None:
    with pytest.raises(KeyError, match=r"\['x', 'y'\]"):
        render("<<x>> <<n>> <<y>>", _facts())
    r = render("<<name>>", _facts(), kind="markdown")
    assert r.text == "a_b & c"
    assert "n" in r.unused
    with pytest.raises(ValueError, match="kind"):
        render("x", _facts(), kind="html")


LATEX = r"""\begin{frontmatter}
\title{A title of nine words that are not counted at all}
\author[a]{Some Author}
\address[a]{Some address, City}
\begin{abstract}
One two three $x^2 + y$ four.% a comment of five words
\end{abstract}
\end{frontmatter}
% wordcount: off
\begin{table}C1 & Current code version & v1 \\ \end{table}
% wordcount: on
\section{Intro}
Five six\_seven \cite{k} \ref{f} \url{https://a.b/c}.
\begin{figure}\includegraphics{f.pdf}\caption{Eight nine}\end{figure}
%\begin{figure}commented out\end{figure}
\begin{thebibliography}{9}\bibitem{k} Not counted either.\end{thebibliography}
"""


def test_word_and_figure_count_latex() -> None:
    # One two three [formula] four | Intro Five six_seven | Eight nine
    assert word_count(LATEX) == 10
    assert figure_count(LATEX) == 1
    c = check_limits(LATEX, max_words=9, max_figures=1)
    assert not c.ok and c.notes == ["10 words, limit 9"]
    assert check_limits(LATEX, max_words=10, max_figures=1).ok


def test_word_and_figure_count_markdown_and_text() -> None:
    md = ("# Title\n\nSome *bold* [link text](http://x).\n\n<!-- wordcount: off -->\n| a | b |\n"
          "<!-- wordcount: on -->\n![A caption](f.png)\n```\ncode block\n```\n")
    assert word_count(md, "markdown") == 7  # Title Some bold link text A caption
    assert figure_count(md, "markdown") == 1
    assert word_count("a b, c-d", "text") == 3
    assert figure_count("anything", "text") == 0


def test_article_build_from_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "myfacts.py").write_text(
        "from trajflow.experiments import Facts\n"
        "def numbers(scale=1):\n"
        "    f = Facts(); f.add('n', 3 * scale, 'myfacts.numbers'); f.add('spare', 1, 'x')\n"
        "    return f\n"
        "def words():\n"
        "    from trajflow.experiments import Fact\n"
        "    return [Fact('w', 'many', 'myfacts.words')]\n", encoding="utf-8")
    (tmp_path / "t.tex.in").write_text("\\begin{abstract}<<n>> and <<w>> words.\\end{abstract}\n",
                                       encoding="utf-8")
    (tmp_path / "a.yaml").write_text(
        "name: demo\ntemplate: t.tex.in\noutput: out/m.tex\nmax_words: 3\nmax_figures: 0\n"
        "providers: [myfacts:numbers, myfacts:words]\noptions: {scale: 2, unused_option: 1}\n",
        encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("myfacts", None)
    art = Article.from_yaml(tmp_path / "a.yaml")
    assert art.describe()["providers"] == ["myfacts:numbers", "myfacts:words"]
    b = art.build()
    assert b.text.startswith("\\begin{abstract}6 and many words.")
    assert b.rendered.unused == ["spare"]
    assert not b.check.ok and b.check.words == 4
    assert (tmp_path / "out" / "m.tex").read_text(encoding="utf-8") == b.text
    chk = json.loads((tmp_path / "out" / "check.json").read_text(encoding="utf-8"))
    assert chk["words"] == 4 and chk["unused_facts"] == ["spare"]
    assert Facts.load(tmp_path / "out" / "facts.json")["n"].source == "myfacts.numbers"
    nowrite = art.build(facts=b.facts, write=False)
    assert nowrite.files == {} and nowrite.text == b.text


def test_article_rejects_unknown_keys_and_bad_providers(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "a.yaml").write_text("template: t\noutput: o\nproviders: []\nextra: 1\n",
                                     encoding="utf-8")
    with pytest.raises(ValueError, match="unknown article keys"):
        Article.from_yaml(tmp_path / "a.yaml")
    (tmp_path / "badfacts.py").write_text("def f():\n    return {'n': 1}\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    art = Article("x", tmp_path / "t", tmp_path / "o", ["badfacts:f"])
    with pytest.raises(TypeError, match="not Facts"):
        art.facts()
