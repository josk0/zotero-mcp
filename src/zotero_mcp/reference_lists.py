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
from bisect import bisect_left

#: Width of the window that is tested, and the step between windows, in characters.
WINDOW = 1500
STEP = 250
#: Windows that must look like references, of the (up to) WINDOW // STEP covering a block.
MIN_FLAGGED = 4
#: Shorter stretches are kept as text.
MIN_SPAN = 2000
#: A numbered segment is notes when at least this share of its entries has no year, or
#: at least this share opens the way notes do (``See``, ``Ibid.``, ``I``, ...).
NOTES_MIN_NO_YEAR = 0.2
NOTES_MIN_NOTE_OPENING = 0.2

_YEAR = re.compile(r"\b(?:1[89]|20)\d\d[a-z]?\b")
_CUE = re.compile(
    r"\b[Pp]p?\.\s*\d|\b[Dd][Oo][Ii]\b|doi\.org|University Press|\bPress\b|\b[Vv]ol\.|\bVerlag\b"
    r"|\d+\s*[–-]\s*\d+\.|\([Ee]ds?\.\)|\bJournal of\b",
)
_INITIAL = re.compile(r"\b[A-Z]\.(?:\s?[A-Z]\.)?[,\s]")
# Headings stand alone on a line; a page break (form feed) also starts one.
_LINE_START = r"(?:^|(?<=\f))"
_LIST_HEADING = re.compile(
    _LINE_START + r"[#*_ \t]*(?:references|bibliography|works cited|literature cited"
    r"|literatur(?:verzeichnis)?)[*_ \t:.]*$",
    re.I | re.M,
)
_NOTES_HEADING = re.compile(_LINE_START + r"[#*_ \t]*(?:notes|endnotes|anmerkungen)[*_ \t:.]*$", re.I | re.M)
# A heading that names both: where a stretch starts and where it is cut, but whether it is
# kept is left to its content (it may hold notes or only citations).
_MIXED_HEADING = re.compile(
    _LINE_START + r"[#*_ \t]*(?:notes and references|references and notes)[*_ \t:.]*$", re.I | re.M
)
# An entry number at a line start or after whitespace: 1.  1)  [1]  or a bare 1 before a capital.
_ENTRY_MARK = re.compile(r"(?:^|(?<=\s))\[?(\d{1,3})[\].)]?\s+(?=[A-Z\"“‘*(\[])", re.M)
# A date for the notes test: any year from 1500 (notes cite old works too), or the marks a
# reference list uses for a work without one, so "n.d." entries do not read as notes.
_ANY_YEAR = re.compile(r"\b(?:1[5-9]|20)\d\d[a-z]?\b|\bn\.\s?d\.|\bforthcoming\b|\bin press\b", re.I)


# How a note opens and a bibliography entry (author or title first) does not.
_NOTE_OPENING = re.compile(
    r"\s*[*_]*(?:see\b|cf\.|ibid\b|id\.|op\.\s?cit|compare\b|quoted\b|cited\b|note\b"
    r"|for (?:a|an|the|further|more|discussion|example|instance)\b|on (?:this|the|that)\b"
    r"|as\b|this\b|that\b|these\b|i\b|it\b|in (?:this|the|my|his|her|their)\b"
    r"|here\b|there\b|but\b|thus\b|vgl\.|siehe\b|ebd\.)",
    re.I,
)


def _block_counts(pattern: re.Pattern[str], text: str, n_blocks: int) -> list[int]:
    """Matches of ``pattern`` per STEP-character block, by start position."""
    counts = [0] * n_blocks
    for m in pattern.finditer(text):
        counts[min(m.start() // STEP, n_blocks - 1)] += 1
    return counts


def _candidate_stretches(text: str) -> list[tuple[int, int]]:
    """Stretches where most windows covering each block look like a reference list."""
    n = len(text)
    n_blocks = (n + STEP - 1) // STEP
    per_window = WINDOW // STEP
    years = _block_counts(_YEAR, text, n_blocks)
    cues = _block_counts(_CUE, text, n_blocks)
    initials = _block_counts(_INITIAL, text, n_blocks)
    # Window w covers blocks w .. w+per_window-1; windows start at every block that leaves
    # a full window, plus the first block when the text is shorter than one window.
    last_start = max(0, n_blocks - per_window)
    flagged = []
    for w in range(last_start + 1):
        sl = slice(w, w + per_window)
        flagged.append(sum(years[sl]) >= 6 and (sum(cues[sl]) >= 4 or sum(initials[sl]) >= 10))
    out: list[tuple[int, int]] = []
    cur: list[int] | None = None
    for blk in range(n_blocks):
        covering = flagged[max(0, blk - per_window + 1) : min(blk, last_start) + 1]
        is_ref = bool(covering) and sum(covering) >= min(MIN_FLAGGED, len(covering))
        if is_ref and cur is None:
            cur = [blk * STEP, min(n, (blk + 1) * STEP)]
        elif is_ref and cur is not None:
            cur[1] = min(n, (blk + 1) * STEP)
        elif cur is not None:
            out.append((cur[0], cur[1]))
            cur = None
    if cur is not None:
        out.append((cur[0], n))
    # The vote reaches a little past a dense stretch; blocks at either edge without a
    # year, a citation cue or an initial are not part of a list (a short dense footnote between body paragraphs
    # would otherwise grow past MIN_SPAN with body text on both sides).
    trimmed = []
    for a, b in out:
        first, last = a // STEP, (b - 1) // STEP
        while first <= last and not (years[first] or cues[first] or initials[first]):
            first += 1
        while last >= first and not (years[last] or cues[last] or initials[last]):
            last -= 1
        if first <= last:
            trimmed.append((first * STEP, min(n, (last + 1) * STEP) if last < n_blocks - 1 else n))
    return trimmed


def _snap_start(text: str, a: int, floor: int = 0) -> int:
    """Move a stretch's start to a list heading close before it, else to the next line start.

    Never before ``floor``, the end of the previous candidate (kept or not), so a stretch
    cannot reach back into one that was kept as notes.
    """
    lo, hi = max(floor, a - WINDOW), min(len(text), a + STEP)
    headings = sorted(
        [m.start() for m in _LIST_HEADING.finditer(text, lo, hi)]
        + [m.start() for m in _MIXED_HEADING.finditer(text, lo, hi)]
    )
    if headings:
        return headings[-1]
    if a == 0 or text[a - 1] == "\n":
        return a
    # Forward, not back: a few entries left in cost less than body text taken out.
    nl = text.find("\n", a, a + STEP)
    return nl + 1 if nl != -1 else a


def _numbered_entries(segment: str) -> list[str]:
    """The entries of the longest increasing run of entry numbers, or [] below 4 entries."""
    best: list[re.Match[str]] = []
    run: list[re.Match[str]] = []
    for m in _ENTRY_MARK.finditer(segment):
        num = int(m.group(1))
        if run and num == int(run[-1].group(1)) + 1:
            run.append(m)
        elif run and num == int(run[-1].group(1)):
            continue  # the same number again: a page number or a repeated mark
        else:
            if len(run) > len(best):
                best = run
            run = [m]
    if len(run) > len(best):
        best = run
    if len(best) < 4:
        return []
    entries = []
    for i, m in enumerate(best):
        end = best[i + 1].start() if i + 1 < len(best) else len(segment)
        entries.append(segment[m.end() : end])
    return entries


def _is_notes(text: str, a: int, b: int) -> bool:
    """Whether ``text[a:b]`` is an endnote section rather than a reference list."""
    lead = text[max(0, a - WINDOW) : min(b, a + STEP)]
    notes_heads = list(_NOTES_HEADING.finditer(lead))
    if notes_heads:
        # A notes heading counts unless a list heading follows it before the segment.
        after = lead[notes_heads[-1].end() :]
        if not _LIST_HEADING.search(after) and not _MIXED_HEADING.search(after):
            return True
    entries = [e for e in _numbered_entries(text[a:b]) if len(e.strip()) > 3]
    if len(entries) < 4:
        return False
    no_year = sum(not _ANY_YEAR.search(e) for e in entries)
    note_opening = sum(bool(_NOTE_OPENING.match(e)) for e in entries)
    return no_year / len(entries) >= NOTES_MIN_NO_YEAR or note_opening / len(entries) >= NOTES_MIN_NOTE_OPENING


def _segments(text: str, a: int, b: int) -> list[tuple[int, int]]:
    """Cut ``[a, b)`` at the list and notes headings inside it."""
    cuts = sorted(
        {m.start() for m in _LIST_HEADING.finditer(text, a + 1, b)}
        | {m.start() for m in _NOTES_HEADING.finditer(text, a + 1, b)}
        | {m.start() for m in _MIXED_HEADING.finditer(text, a + 1, b)}
    )
    bounds = [a, *cuts, b]
    return [(x, y) for x, y in zip(bounds, bounds[1:]) if y > x]


def find_reference_spans(text: str) -> list[tuple[int, int]]:
    """The ``[start, end)`` ranges of ``text`` that are reference lists, sorted and disjoint.

    Endnote sections and stretches shorter than :data:`MIN_SPAN` are not included.
    """
    if not text or len(text) < MIN_SPAN:
        return []
    spans: list[tuple[int, int]] = []
    floor = 0
    for a, b in _candidate_stretches(text):
        a = max(_snap_start(text, a, floor), floor)
        floor = b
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


def covered(spans: list[tuple[int, int]], offset: int) -> bool:
    """Whether ``offset`` lies inside one of the sorted ``spans``."""
    i = bisect_left(spans, (offset + 1,)) - 1
    return i >= 0 and spans[i][0] <= offset < spans[i][1]
