"""Find the reference lists in an attachment's text, to leave them out of the passage index.

Used when ``semantic_search.chunking.strip_reference_lists`` is on. Pure functions: no I/O,
no model. A bibliography indexed as passages is clutter in search results (its passages
match a query by the titles they list, not by what the document says) and costs index space
and embedding calls.

Detection works on density, not on line structure, because text extracted from PDFs often
runs the entries of a list together. Endnote sections are kept: they often hold the
author's own argument. Numbering alone does not mark notes, since bibliographies are
numbered too (``1.``, ``1)``, ``[1]``); what tells the two apart is that nearly every entry
of a bibliography has a year, while notes include ``Ibid.``, short forms and discursive
text without one.
"""

from __future__ import annotations

import re

#: Width of the window that is tested, and the step between windows, in characters.
WINDOW = 1500
STEP = 250
#: Windows that must look like references, of the (up to) WINDOW // STEP covering a block.
MIN_FLAGGED = 4
#: Shorter stretches are kept as text.
MIN_SPAN = 2000
#: Kept text shorter than this (a page number, a title line) leaves the list-only file whole.
MIN_KEPT = 200
#: A numbered segment is notes when at least this share of its entries has no year, or
#: at least this share opens the way notes do (``See``, ``Ibid.``, ``I``, ...). On the
#: evaluation library no numbered reference list had an entry opening that way, while
#: endnote sections made almost wholly of dated full citations had one in 5 to 20.
NOTES_MIN_NO_YEAR = 0.2
NOTES_MIN_NOTE_OPENING = 0.03

_YEAR = re.compile(r"\b(?:1[89]|20)\d\d[a-z]?\b")
# A page range ends an entry ("123–145."); a decimal range ("0.31-0.53") is no cue.
_CUE = re.compile(
    r"\b[Pp]p?\.\s*\d|\b[Dd][Oo][Ii]\b|University Press|\bPress\b|\b[Vv]ol\.|\bVerlag\b"
    r"|(?<![.,])\d+\s*[–-]\s*\d+\.(?!\d)|\([Ee]ds?\.\)|\bJournal of\b",
)
# An author initial; place and era abbreviations (U.S., E.U., D.C., B.C.) are not initials.
# A line that ends with a year, as entries without page numbers do ("..., 31, 2018.").
_YEAR_AT_LINE_END = re.compile(r"\b(?:1[89]|20)\d\d[a-z]?\)?\.?[ \t]*\r?$", re.M)
_INITIAL = re.compile(r"(?<![A-Z]\.)\b(?!(?:U\.[SKN]|E\.U|D\.C|A\.D|B\.C|A\.M|P\.M)\.)[A-Z]\.(?:\s?[A-Z]\.)?[,\s]")
# Headings stand alone on a line; a page break (form feed) also starts one.
_LINE_START = r"(?:^|(?<=\f))"
_LIST_HEADING = re.compile(
    _LINE_START + r"[#*_ \t]*(?:references|bibliography|works cited|literature cited"
    r"|literatur(?:verzeichnis)?)[*_ \t:.]*\r?$",
    re.I | re.M,
)
_NOTES_HEADING = re.compile(_LINE_START + r"[#*_ \t]*(?:notes|endnotes|anmerkungen)[*_ \t:.]*\r?$", re.I | re.M)
# A heading that names both: where a stretch starts and where it is cut, but whether it is
# kept is left to its content (it may hold notes or only citations).
_MIXED_HEADING = re.compile(
    _LINE_START + r"[#*_ \t]*(?:notes and references|references and notes)[*_ \t:.]*\r?$", re.I | re.M
)
# An entry number at a line start or after whitespace: 1.  1)  [1]  or a bare 1, before a
# capital (any script) or a note's lower-case opening (vgl., ebd., cf., ibid., id., see).
_ENTRY_MARK = re.compile(
    r"(?:^|(?<=\s))\[?(\d{1,3})[\].)]?\s+"
    r"(?=[^\W\d_a-z]|[\"“‘*(\[]|(?:vgl|ebd|cf|ibid|id|see|siehe)\b)",
    re.M,
)
# A date for the notes test: any year from 1500 (notes cite old works too), or the marks a
# reference list uses for a work without one, so "n.d." entries do not read as notes.
_ANY_YEAR = re.compile(r"\b(?:1[5-9]|20)\d\d[a-z]?\b|\bn\.\s?d\.|\bforthcoming\b|\bin press\b", re.I)


# How a note opens and a bibliography entry (author or title first) does not.
_NOTE_OPENING = re.compile(
    r"\s*[*_]*(?:see\b|cf\.|ibid\b|id\.|op\.\s?cit|compare\b|quoted\b|cited\b|note\b"
    r"|for (?:a|an|the|further|more|discussion|example|instance)\b|on (?:this|the|that)\b"
    r"|as\b|this\b|that\b|these\b|i\b(?!\.)|it\b|in (?:this|the|my|his|her|their)\b"
    r"|here\b|there\b|but\b|thus\b|vgl\.|siehe\b|ebd\.)",
    re.I,
)


def _block_counts(pattern: re.Pattern[str], text: str, n_blocks: int) -> list[int]:
    """Matches of ``pattern`` per STEP-character block, by start position."""
    counts = [0] * n_blocks
    for m in pattern.finditer(text):
        counts[min(m.start() // STEP, n_blocks - 1)] += 1
    return counts


class _Counts:
    """Years, citation cues and initials per STEP-character block of a text."""

    def __init__(self, text: str) -> None:
        self.n = len(text)
        self.n_blocks = (self.n + STEP - 1) // STEP
        self.years = _block_counts(_YEAR, text, self.n_blocks)
        self.cues = _block_counts(_CUE, text, self.n_blocks)
        self.initials = _block_counts(_INITIAL, text, self.n_blocks)

    def any_signal(self, blk: int) -> bool:
        return bool(self.years[blk] or self.cues[blk] or self.initials[blk])


def _candidate_stretches(c: _Counts) -> list[tuple[int, int]]:
    """Stretches where most windows covering each block look like a reference list."""
    n, n_blocks = c.n, c.n_blocks
    per_window = WINDOW // STEP
    # Window w covers blocks w .. w+per_window-1; windows start at every block that leaves
    # a full window, plus the first block when the text is shorter than one window.
    last_start = max(0, n_blocks - per_window)
    flagged = []
    for w in range(last_start + 1):
        sl = slice(w, w + per_window)
        flagged.append(sum(c.years[sl]) >= 6 and (sum(c.cues[sl]) >= 4 or sum(c.initials[sl]) >= 10))
    out: list[tuple[int, int]] = []
    cur: list[int] | None = None
    for blk in range(n_blocks):
        covering = flagged[max(0, blk - per_window + 1) : min(blk, last_start) + 1]
        is_ref = bool(covering) and sum(covering) >= min(MIN_FLAGGED, len(covering))
        if is_ref and cur is None:
            cur = [blk, blk]
        elif is_ref and cur is not None:
            cur[1] = blk
        elif cur is not None:
            out.append((cur[0], cur[1]))
            cur = None
    if cur is not None:
        out.append((cur[0], cur[1]))
    # The vote reaches a little past a dense stretch: edge blocks without a year, a cue or
    # an initial are not part of a list. _snap_end then cuts the end back to the list's
    # last line, so a short dense footnote does not grow past MIN_SPAN with the body text
    # after it. (Requiring a cue or initial at the start too would lose lists whose entries
    # give full first names and no page numbers.)
    trimmed = []
    for first, last in out:
        while first <= last and not c.any_signal(first):
            first += 1
        while last >= first and not c.any_signal(last):
            last -= 1
        if first <= last:
            trimmed.append((first * STEP, n if last == n_blocks - 1 else (last + 1) * STEP))
    return trimmed


def _headings(pattern: re.Pattern[str], text: str, lo: int, hi: int) -> list[int]:
    """Starts of the headings in ``[lo, hi)``, each tested against its whole line.

    ``finditer``'s ``endpos`` would let ``$`` match in the middle of a line.
    """
    eol = text.find("\n", hi)
    end = len(text) if eol == -1 else eol
    return [m.start() for m in pattern.finditer(text, lo, end) if m.start() < hi]


def _snap_start(text: str, a: int, c: _Counts, floor: int = 0) -> int:
    """Move a stretch's start to a list heading close before it, else to the next line start.

    Never before ``floor``, the end of the previous candidate (kept or not), so a stretch
    cannot reach back into one that was kept as notes; and never back across a block with
    no year, cue or initial, which is body text, not a preamble to the list.
    """
    lo, hi = max(floor, a - WINDOW), min(len(text), a + STEP)
    headings = sorted(_headings(_LIST_HEADING, text, lo, hi) + _headings(_MIXED_HEADING, text, lo, hi))
    for h in reversed(headings):
        if h >= a or all(c.any_signal(k) for k in range(h // STEP + 1, a // STEP)):
            return h
        break
    if a == 0 or text[a - 1] == "\n":
        return a
    # Forward, not back: a few entries left in cost less than body text taken out.
    nl = text.find("\n", a, a + STEP)
    return nl + 1 if nl != -1 else a


# A line that looks like the heading of what follows a list: short, after a blank line or a
# page break, with no year and no closing full stop or comma ("Appendix", "## Chapter 2").
_HEADING_LIKE = re.compile(
    r"(?:(?<=\n\n)|(?<=\f)|(?<=\n\r\n))[ \t#*_]*[A-Z0-9][^\n]{0,78}(?<![.,;:])[ \t*_]*\r?$", re.M
)


def _snap_end(text: str, a: int, b: int) -> int:
    """Move a stretch's end to the end of the line of its last citation cue or initial,
    or of its last line that ends with a year; never past a heading near the end.

    The vote and the block grid reach past a list, or stop a line short of its end. What
    follows a list (a heading, the next chapter's first lines, a sentence that mentions a
    year) stays as text. Without a line break the end moves to the first full stop after
    that cue.
    """
    n = len(text)
    if b >= n:
        return n
    # The vote can also stop short of the last entry or two: look one block past the end.
    hi = min(n, b + STEP)
    last = -1
    for pattern in (_CUE, _INITIAL, _YEAR_AT_LINE_END):
        for m in pattern.finditer(text, max(a, b - WINDOW), hi):
            last = max(last, m.end())
    if last == -1:
        end = b
    elif (nl := text.find("\n", last, hi)) != -1:
        end = nl + 1
    elif (stop := text.find(". ", last, hi)) != -1:
        end = stop + 2
    else:
        end = max(b, last)
    # A heading in the last block or past it starts what follows the list.
    for m in _HEADING_LIKE.finditer(text, max(a, b - STEP), end):
        if not _YEAR.search(m.group()):
            return m.start()
    return end


def _numbered_entries(segment: str) -> list[str]:
    """The entries of the longest chain of entry numbers 1, 2, 3 ..., or [] below 4 entries.

    A number that does not continue a chain (a page cited in a note, a volume, a day of
    the month, a page number of the PDF) is skipped, not taken as the end of the run.
    """
    chains: dict[int, list[re.Match[str]]] = {}
    for m in _ENTRY_MARK.finditer(segment):
        num = int(m.group(1))
        prev = chains.get(num - 1)
        chain = [*prev, m] if prev else [m]
        # The same number again (a page number, a volume, a repeated mark) replaces the
        # earlier one only when it continues a longer chain.
        if len(chain) > len(chains.get(num, ())):
            chains[num] = chain
    best = max(chains.values(), key=len, default=[])
    if len(best) < 4:
        return []
    # Numbers this far apart are page numbers or volumes, not the entries of a list.
    if (best[-1].start() - best[0].start()) / (len(best) - 1) > WINDOW:
        return []
    entries = []
    for i, m in enumerate(best):
        end = best[i + 1].start() if i + 1 < len(best) else len(segment)
        entries.append(segment[m.end() : end])
    return entries


def _is_notes(text: str, a: int, b: int) -> bool:
    """Whether ``text[a:b]`` is an endnote section rather than a reference list."""
    lo, hi = max(0, a - WINDOW), min(b, a + STEP)
    notes_heads = _headings(_NOTES_HEADING, text, lo, hi)
    if notes_heads:
        # A notes heading counts unless a list heading follows it before the segment.
        after = notes_heads[-1] + 1
        if not _headings(_LIST_HEADING, text, after, hi) and not _headings(_MIXED_HEADING, text, after, hi):
            return True
    entries = [e for e in _numbered_entries(text[a:b]) if len(e.strip()) >= 3]
    if len(entries) < 4:
        return False
    no_year = sum(not _ANY_YEAR.search(e) for e in entries)
    note_opening = sum(bool(_NOTE_OPENING.match(e)) for e in entries)
    return no_year / len(entries) >= NOTES_MIN_NO_YEAR or note_opening / len(entries) >= NOTES_MIN_NOTE_OPENING


def _segments(text: str, a: int, b: int) -> list[tuple[int, int]]:
    """Cut ``[a, b)`` at the list and notes headings inside it."""
    cuts = sorted(
        set(_headings(_LIST_HEADING, text, a + 1, b))
        | set(_headings(_NOTES_HEADING, text, a + 1, b))
        | set(_headings(_MIXED_HEADING, text, a + 1, b))
    )
    bounds = [a, *cuts, b]
    return [(x, y) for x, y in zip(bounds, bounds[1:]) if y > x]


def find_reference_spans(text: str) -> list[tuple[int, int]]:
    """The ``[start, end)`` ranges of ``text`` that are reference lists, sorted and disjoint.

    Endnote sections and stretches shorter than :data:`MIN_SPAN` are not included.
    """
    if not text or len(text) < MIN_SPAN:
        return []
    counts = _Counts(text)
    spans: list[tuple[int, int]] = []
    floor = 0
    for a, b in _candidate_stretches(counts):
        a = max(_snap_start(text, a, counts, floor), floor)
        b, raw_b = _snap_end(text, a, b), b
        floor = max(b, raw_b)
        if b - a < MIN_SPAN:
            continue
        for x, y in _segments(text, a, b):
            if y - x >= MIN_SPAN and not _is_notes(text, x, y):
                if spans and spans[-1][1] == x:
                    spans[-1] = (spans[-1][0], y)
                else:
                    spans.append((x, y))
    return spans


def split_into_passages_excluding(
    text: str,
    spans: list[tuple[int, int]],
    chunk_size: int,
    overlap: int,
    max_chunks: int,
) -> list[tuple[str, int, int]]:
    """Split the parts of ``text`` outside ``spans`` into passages, with offsets into ``text``.

    Each part between spans is split by ``split_into_passages`` on its own, so no passage
    crosses a span. ``max_chunks`` caps the total.
    """
    from .semantic_search import split_into_passages

    passages: list[tuple[str, int, int]] = []
    bounds = [0]
    for a, b in spans:
        bounds.extend((a, b))
    bounds.append(len(text))
    for start, end in zip(bounds[::2], bounds[1::2]):
        if len(passages) >= max_chunks:
            break
        region = text[start:end]
        if not region.strip():
            continue
        base = start + (len(region) - len(region.lstrip()))
        for chunk, c0, c1 in split_into_passages(region, chunk_size, overlap, max_chunks - len(passages)):
            passages.append((chunk, base + c0, base + c1))
    return passages
