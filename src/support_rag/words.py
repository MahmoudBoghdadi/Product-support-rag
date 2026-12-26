"""Turn squashed attribute names back into words.

WANDS stores "seatheight-floortoseat" and "additionaltoolsrequirednotincluded".
Neither keyword search nor an embedding model can do much with those, so each
name is split into the most likely sequence of words. The word frequencies come
from the catalog's own product names and descriptions.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from functools import lru_cache

# Prefixes the supplier system adds and spellings the splitter cannot know.
FIXES = {
    "dsprimaryproductstyle": "primary style",
    "dssecondaryproductstyle": "secondary style",
    "dswoodtone": "wood tone",
    "ofstepsrequired": "number of steps required",
    "ofpiecestobeassembled": "number of pieces to be assembled",
    "ofhardwarepiecesincluded": "number of hardware pieces included",
    "suggestednumberofpeopleforassemblyinstall": "suggested number of people for assembly",
    "estimatedtimetosetup": "estimated time to set up",
    "boxspringrequired": "box spring required",
    "tipoverrestraintdeviceincluded": "tip over restraint device included",
    "clearancefromfloortoundersideofbed": "clearance from floor to underside of bed",
    "firacertified": "fira certified",
    "tscatitlevicompliantformaldehydeemissions": "tsca title vi compliant formaldehyde emissions",
}

# Words that spec names use and the listings' own text hardly ever does.
EXTRA_WORDS = (
    "accommodated asme bifma cuddler fractals handing labelling lacey proposition "
    "remanufactured reporting resistances restriction surfaced title tsca"
).split()

# "overallwidth-sidetoside" reads better as "overall width (side to side)", while
# the dash in "non-toxic" or "built-inusbport" is part of the word.
DIRECTION = re.compile(r"(side|top|front|end|head|floor|seat|arm|base|length|width)\w*to\w+")

MAX_WORD = 20
MIN_COUNT = 3


class Splitter:
    def __init__(self, texts: Iterable[str]) -> None:
        counts = Counter(w for text in texts for w in re.findall(r"[a-z]+", text.lower()))
        for word in EXTRA_WORDS:
            counts[word] = max(counts[word], MIN_COUNT)
        self.counts = {
            w: n for w, n in counts.items() if n >= MIN_COUNT and (len(w) > 1 or w == "a")
        }
        self.total = sum(self.counts.values())
        self._split = lru_cache(maxsize=None)(self._best_split)

    def _score(self, word: str) -> float:
        if word in self.counts:
            return math.log(self.counts[word] / self.total)
        # Unknown words are possible, but get less likely with every letter.
        return math.log(10 / self.total) - len(word) * math.log(10)

    def _best_split(self, text: str) -> str:
        best = [(0.0, 0)]
        for end in range(1, len(text) + 1):
            best.append(
                max(
                    (best[start][0] + self._score(text[start:end]), start)
                    for start in range(max(0, end - MAX_WORD), end)
                )
            )
        words = []
        end = len(text)
        while end:
            start = best[end][1]
            words.append(text[start:end])
            end = start
        return " ".join(reversed(words))

    def label(self, attribute: str) -> str:
        if attribute in FIXES:
            return FIXES[attribute]
        attribute = re.sub(r"dcor(?!d)", "decor", attribute)  # the é of "décor" got lost
        name, _, detail = attribute.partition("-")
        parts = [name, detail] if DIRECTION.match(detail) else [attribute]
        spoken = [
            " ".join(
                self._split(piece) if piece.isalpha() else piece
                for piece in re.findall(r"[a-z]+|[^a-z\s]+", part)
            )
            for part in parts
        ]
        spoken = [re.sub(r"\s*-\s*", "-", s) for s in spoken]
        return f"{spoken[0]} ({spoken[1]})" if len(spoken) == 2 else spoken[0]
