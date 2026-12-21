"""Manuscripts as configurations of the package: named facts, templates and journal limits.

Every number in a manuscript built here is a *fact*: a named value computed by code, with the
source it came from (a function, a run record, a published article). A template holds the prose
and placeholders ``<<name>>`` or ``<<name:spec>>`` (a Python format specification); rendering
refuses a placeholder without a fact and reports facts that are never used, so the text cannot
carry a number that no code produced. :func:`check_limits` counts words and figures by a
journal's rule (regions between ``wordcount: off`` and ``wordcount: on`` comment lines are left
out, for metadata tables); :class:`Article` reads a YAML configuration, calls the fact
providers, renders, checks and writes the manuscript beside ``facts.json`` and ``check.json``.

Guide: ``docs/experiments.md`` (section *Manuscripts*).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trajflow.summary import Describable

__all__ = [
    "Article",
    "ArticleBuild",
    "Fact",
    "Facts",
    "LimitCheck",
    "Rendered",
    "check_limits",
    "figure_count",
    "placeholders",
    "render",
    "word_count",
]

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_PLACEHOLDER = re.compile(r"<<\s*([A-Za-z_][A-Za-z0-9_.]*)\s*(?::([^<>]*))?>>")
_LATEX_SPECIAL = {"\\": r"\textbackslash{}", "%": r"\%", "&": r"\&", "#": r"\#", "_": r"\_",
                  "$": r"\$", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
                  "^": r"\textasciicircum{}"}
KINDS = ("latex", "markdown", "text")


@dataclass(frozen=True)
class Fact(Describable):
    """One named value of a manuscript.

    Attributes:
        name: Identifier used in placeholders (letters, digits, ``_`` and ``.``).
        value: A JSON value (number, string, boolean, list or mapping).
        source: Where the value comes from (function, file, run record, article).
        fmt: Default format specification (``",d"``, ``".2f"``, ...); ``None``: integers with
            thousands separators, floats with three significant digits, strings as they are.
        raw: Insert the text without escaping (LaTeX commands, URLs).
    """

    name: str
    value: Any
    source: str
    fmt: str | None = None
    raw: bool = False

    def text(self, spec: str | None = None) -> str:
        """The value formatted with ``spec`` (or :attr:`fmt`, or the default rule)."""
        s = spec if spec else self.fmt
        v = self.value
        if s:
            return format(v, s)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return str(v)
        if isinstance(v, int):
            return f"{v:,}"
        return f"{v:.3g}"


class Facts(Describable):
    """An ordered collection of :class:`Fact`; names are unique."""

    def __init__(self, facts: Sequence[Fact] = ()) -> None:
        """Collect ``facts`` (names must be unique)."""
        self._facts: dict[str, Fact] = {}
        for f in facts:
            self._put(f)

    def _put(self, fact: Fact) -> Fact:
        if not _NAME.match(fact.name):
            raise ValueError(f"invalid fact name {fact.name!r}")
        if fact.name in self._facts:
            raise ValueError(f"fact {fact.name!r} is already defined "
                             f"(source {self._facts[fact.name].source!r})")
        try:
            json.dumps(fact.value)
        except TypeError as exc:
            raise TypeError(f"fact {fact.name!r}: value is not JSON-serialisable") from exc
        if not fact.source.strip():
            raise ValueError(f"fact {fact.name!r} has no source")
        self._facts[fact.name] = fact
        return fact

    def add(self, name: str, value: Any, source: str, fmt: str | None = None,
            raw: bool = False) -> Fact:
        """Add a fact; a name may be defined once."""
        if hasattr(value, "item") and callable(value.item):
            value = value.item()  # numpy scalars
        return self._put(Fact(name, value, source, fmt, raw))

    def update(self, other: Facts | Sequence[Fact]) -> None:
        """Add every fact of ``other`` (duplicates are refused)."""
        for f in (other.values() if isinstance(other, Facts) else other):
            self._put(f)

    def values(self) -> list[Fact]:
        """The facts in insertion order."""
        return list(self._facts.values())

    def names(self) -> list[str]:
        """The names in insertion order."""
        return list(self._facts)

    def __getitem__(self, name: str) -> Fact:
        """The fact called ``name``."""
        return self._facts[name]

    def __contains__(self, name: object) -> bool:
        """Whether a fact called ``name`` exists."""
        return name in self._facts

    def __iter__(self) -> Iterator[str]:
        """Names in insertion order."""
        return iter(self._facts)

    def __len__(self) -> int:
        """Number of facts."""
        return len(self._facts)

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """``name -> {value, source, fmt, raw}`` (JSON)."""
        return {f.name: {"value": f.value, "source": f.source, "fmt": f.fmt, "raw": f.raw}
                for f in self._facts.values()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Mapping[str, Any]]) -> Facts:
        """Inverse of :meth:`to_dict`."""
        return cls([Fact(k, v["value"], str(v["source"]), v.get("fmt"), bool(v.get("raw", False)))
                    for k, v in data.items()])

    def save(self, path: str | Path) -> Path:
        """Write :meth:`to_dict` as JSON."""
        p = Path(path)
        p.write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False) + "\n",
                     encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> Facts:
        """Read a file written by :meth:`save`."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def describe(self) -> dict[str, Any]:
        """Number of facts and their sources."""
        sources = sorted({f.source for f in self._facts.values()})
        return {"n_facts": len(self._facts), "sources": sources}


def placeholders(template: str) -> list[str]:
    """Fact names used by ``template``, in order of first use."""
    seen: dict[str, None] = {}
    for m in _PLACEHOLDER.finditer(template):
        seen.setdefault(m.group(1), None)
    return list(seen)


def _escape(text: str, kind: str) -> str:
    if kind == "latex":
        return "".join(_LATEX_SPECIAL.get(c, c) for c in text)
    return text


@dataclass
class Rendered(Describable):
    """A rendered template.

    Attributes:
        text: The text with every placeholder replaced.
        used: Facts used, in order of first use.
        unused: Facts given but never used.
    """

    text: str
    used: list[str]
    unused: list[str]


def render(template: str, facts: Facts, kind: str = "latex") -> Rendered:
    """Replace ``<<name>>`` / ``<<name:spec>>`` by the facts' text.

    Text is escaped for LaTeX when ``kind="latex"``, except facts marked ``raw``.

    Raises:
        KeyError: Listing every placeholder without a fact.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    used = placeholders(template)
    missing = [n for n in used if n not in facts]
    if missing:
        raise KeyError(f"placeholders without a fact: {missing}")

    def sub(m: re.Match[str]) -> str:
        f = facts[m.group(1)]
        spec = (m.group(2) or "").strip() or None
        t = f.text(spec)
        return t if f.raw else _escape(t, kind)

    text = _PLACEHOLDER.sub(sub, template)
    return Rendered(text, used, [n for n in facts if n not in set(used)])


_OFF = re.compile(r"^\s*(%|<!--)\s*wordcount:\s*off\b.*$", re.MULTILINE)
_ON = re.compile(r"^\s*(%|<!--)\s*wordcount:\s*on\b.*$", re.MULTILINE)
_LATEX_DROP_ARGS = ("title", "author", "address", "affiliation", "ead", "cortext", "journal",
                    "label", "ref", "eqref", "cite", "citep", "citet", "url", "href",
                    "includegraphics", "bibliographystyle", "bibliography", "usepackage",
                    "documentclass", "corref", "fnref", "tnotetext", "fntext", "begin", "end")


def _drop_regions(text: str) -> str:
    out, pos = [], 0
    while True:
        m = _OFF.search(text, pos)
        if m is None:
            out.append(text[pos:])
            break
        out.append(text[pos:m.start()])
        n = _ON.search(text, m.end())
        pos = len(text) if n is None else n.end()
    return "".join(out)


def _strip_latex(text: str) -> str:
    t = re.sub(r"(?<!\\)%.*", "", text)
    t = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", " ", t, flags=re.S)
    t = re.sub(r"\\begin\{(equation|align|displaymath)\*?\}.*?\\end\{\1\*?\}", " x ", t,
               flags=re.S)
    t = re.sub(r"\$\$.*?\$\$|\$[^$]*\$", " x ", t, flags=re.S)
    for cmd in _LATEX_DROP_ARGS:
        t = re.sub(r"\\" + cmd + r"\*?(\[[^\]]*\])*(\{[^{}]*\})?", " ", t)
    t = re.sub(r"\\[A-Za-z]+\*?(\[[^\]]*\])?", " ", t)
    t = re.sub(r"\\([%&#_$])", r"\1", t)
    t = re.sub(r"\\.", " ", t)
    return re.sub(r"[{}]", " ", t)


def _strip_markdown(text: str) -> str:
    t = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r" \1 ", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r" \1 ", t)
    return re.sub(r"[#*_`>|]", " ", t)


def word_count(text: str, kind: str = "latex") -> int:
    """Words of ``text``: tokens holding a letter or digit.

    Left out: regions between ``wordcount: off`` and ``wordcount: on`` comment lines (``%`` in
    LaTeX, ``<!-- -->`` in Markdown), comments, the bibliography, title, author and address
    commands, labels, references, citations and URLs. A formula counts as one word.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    t = _drop_regions(text)
    if kind == "latex":
        t = _strip_latex(t)
    elif kind == "markdown":
        t = _strip_markdown(t)
    return sum(1 for w in t.split() if re.search(r"\w", w))


def figure_count(text: str, kind: str = "latex") -> int:
    """Figures: ``figure``/``figure*`` environments (LaTeX) or images (Markdown)."""
    t = _drop_regions(text)
    if kind == "latex":
        return len(re.findall(r"\\begin\{figure\*?\}", re.sub(r"(?<!\\)%.*", "", t)))
    if kind == "markdown":
        return len(re.findall(r"!\[[^\]]*\]\([^)]*\)", t))
    return 0


@dataclass
class LimitCheck(Describable):
    """Words and figures against a journal's limits.

    Attributes:
        words: Counted words (:func:`word_count`).
        figures: Counted figures (:func:`figure_count`).
        max_words: Limit, or ``None``.
        max_figures: Limit, or ``None``.
        ok: Both limits met.
        notes: One line per exceeded limit.
    """

    words: int
    figures: int
    max_words: int | None
    max_figures: int | None
    ok: bool
    notes: list[str] = field(default_factory=list)


def check_limits(text: str, max_words: int | None = None, max_figures: int | None = None,
                 kind: str = "latex") -> LimitCheck:
    """Count words and figures of ``text`` and compare them with the limits."""
    w, f = word_count(text, kind), figure_count(text, kind)
    notes = []
    if max_words is not None and w > max_words:
        notes.append(f"{w} words, limit {max_words}")
    if max_figures is not None and f > max_figures:
        notes.append(f"{f} figures, limit {max_figures}")
    return LimitCheck(w, f, max_words, max_figures, not notes, notes)


@dataclass
class ArticleBuild(Describable):
    """Result of :meth:`Article.build`.

    Attributes:
        text: The rendered manuscript.
        facts: All facts.
        rendered: Used and unused facts.
        check: Limits.
        files: Files written (``manuscript``, ``facts``, ``check``).
    """

    text: str
    facts: Facts
    rendered: Rendered
    check: LimitCheck
    files: dict[str, str]


@dataclass
class Article(Describable):
    """A manuscript configuration.

    Attributes:
        name: Article name.
        template: Template file.
        output: Manuscript file to write.
        providers: ``"module:function"`` names; each function returns :class:`Facts` (or a
            sequence of :class:`Fact`) and takes no required argument.
        kind: ``"latex"``, ``"markdown"`` or ``"text"``.
        max_words: Word limit of the journal, or ``None``.
        max_figures: Figure limit, or ``None``.
        options: Keyword arguments passed to every provider that accepts them by name.
    """

    name: str
    template: Path
    output: Path
    providers: list[str]
    kind: str = "latex"
    max_words: int | None = None
    max_figures: int | None = None
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Article:
        """Read an article configuration.

        Keys: ``name, template, output, providers, kind, max_words, max_figures, options``;
        files are relative to the YAML file.
        """
        import yaml

        p = Path(path)
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError(f"{p} does not hold a mapping")
        keys = {"name", "template", "output", "providers", "kind", "max_words", "max_figures",
                "options"}
        if set(data) - keys:
            raise ValueError(f"unknown article keys {sorted(set(data) - keys)}")
        root = p.parent
        return cls(str(data.get("name", p.stem)), root / data["template"], root / data["output"],
                   [str(x) for x in data["providers"]], str(data.get("kind", "latex")),
                   data.get("max_words"), data.get("max_figures"), dict(data.get("options") or {}))

    def facts(self) -> Facts:
        """Call every provider and collect the facts."""
        import inspect

        from trajflow.experiments.run import resolve

        out = Facts()
        for name in self.providers:
            fn = resolve(name)
            params = inspect.signature(fn).parameters
            kw = {k: v for k, v in self.options.items() if k in params}
            got = fn(**kw)
            if not isinstance(got, (Facts, list, tuple)):
                raise TypeError(f"provider {name} returned {type(got).__name__}, not Facts")
            out.update(got)
        return out

    def build(self, facts: Facts | None = None, write: bool = True) -> ArticleBuild:
        """Render the template with the facts (computed if not given) and check the limits.

        With ``write``, the manuscript, ``facts.json`` and ``check.json`` are written beside
        :attr:`output`.
        """
        fs = self.facts() if facts is None else facts
        rend = render(self.template.read_text(encoding="utf-8"), fs, self.kind)
        chk = check_limits(rend.text, self.max_words, self.max_figures, self.kind)
        files: dict[str, str] = {}
        if write:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.output.write_text(rend.text, encoding="utf-8")
            fp = fs.save(self.output.parent / "facts.json")
            cp = self.output.parent / "check.json"
            cp.write_text(json.dumps({"article": self.name, **chk.describe(),
                                      "unused_facts": rend.unused}, indent=1) + "\n",
                          encoding="utf-8")
            files = {"manuscript": str(self.output), "facts": str(fp), "check": str(cp)}
        return ArticleBuild(rend.text, fs, rend, chk, files)

    def describe(self) -> dict[str, Any]:
        """Name, files, providers and limits."""
        return {"name": self.name, "template": str(self.template), "output": str(self.output),
                "providers": self.providers, "kind": self.kind, "max_words": self.max_words,
                "max_figures": self.max_figures}
