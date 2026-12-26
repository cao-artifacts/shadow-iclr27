"""capsweep analyzer: code/round1/S22/b6_subspace.py (imported, never modified) with its split gate neutralised.

b6_subspace computes the five extra random-basis seeds (random_s<seed>.r{1,8}.*) only when
`int(ctx.seq_index) in b6_subspace.TEST_SEQS` (TEST_SEQS = (4, 5, 6, 7), the archived test items).  On fresh items
(indices 1, 2, 4, 5, 6, 8, 9, 11, ...) that gate would compute the extras for items 4-6 only, so rows of one sweep
would carry different key sets.  Here TEST_SEQS is replaced, in this process only, by a container that contains
every index: every window gets the extras, exactly as every archived test window did (so the archived test rows
of seq 4 are reproduced unchanged).  Nothing else differs.

    --analyzer b6sub=code/rebuttal/fresh_struct/analyzers/b6_subspace_all.py:analyze
"""
from __future__ import annotations

from pathlib import Path
import sys

_S22 = Path(__file__).resolve().parents[3] / "round1" / "S22"
if str(_S22) not in sys.path:
    sys.path.insert(0, str(_S22))

import b6_subspace as _B  # noqa: E402


class _EveryIndex:
    def __contains__(self, item):
        return True

    def __repr__(self):
        return "EveryIndex()"


ARCHIVED_TEST_SEQS = tuple(_B.TEST_SEQS)
_B.TEST_SEQS = _EveryIndex()
analyze = _B.analyze
