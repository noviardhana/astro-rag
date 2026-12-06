"""Check that the [n] citations in an answer point to papers that were actually provided."""
from __future__ import annotations

import re
from dataclasses import dataclass

# [1]  [2,4]  [1, 2]  [1-3]  [1–3]
_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,\-–]\s*\d+)*)\]")
_MAX_RANGE = 50


@dataclass(frozen=True)
class CitationCheck:
    cited: tuple[int, ...]          # every distinct number cited in the answer
    invalid: tuple[int, ...]        # cited numbers outside 1..n_sources

    @property
    def has_citations(self) -> bool:
        return bool(self.cited)

    @property
    def all_valid(self) -> bool:
        return not self.invalid


def extract_citations(answer: str) -> set[int]:
    """All citation numbers in `answer`; ranges such as [1-3] are expanded to 1, 2, 3."""
    numbers: set[int] = set()
    for group in _CITATION_RE.findall(answer or ""):
        for part in re.split(r"\s*,\s*", group):
            if re.search(r"[-–]", part):
                lo_s, hi_s = re.split(r"\s*[-–]\s*", part, maxsplit=1)
                lo, hi = int(lo_s), int(hi_s)
                if lo <= hi and hi - lo <= _MAX_RANGE:
                    numbers.update(range(lo, hi + 1))
                else:
                    numbers.update((lo, hi))
            else:
                numbers.add(int(part))
    return numbers


def check_citations(answer: str, n_sources: int) -> CitationCheck:
    """Compare the citations in `answer` with the `n_sources` papers that were provided."""
    cited = extract_citations(answer)
    invalid = sorted(n for n in cited if not 1 <= n <= n_sources)
    return CitationCheck(tuple(sorted(cited)), tuple(invalid))
