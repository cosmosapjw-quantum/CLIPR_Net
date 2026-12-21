"""Late, repeated and foreign responses on a feedback ledger.

    python examples/ledger_feedback.py
"""

import os
import tempfile

from clipr_net.ledger import Ledger, Receipt

with tempfile.TemporaryDirectory() as tmp:
    journal = os.path.join(tmp, "journal")
    ledger = Ledger("game-7/search-0", lifetime=4, journal=journal)

    # Three reads issued at ticks 0, 1 and 2; each response is due one tick later.
    first, second, third = (ledger.issue(tick, action=1, delay=1) for tick in range(3))

    print("on time     ", ledger.resolve(first, bit=1, tick=1)[0])    # applied
    print("again       ", ledger.resolve(first, bit=1, tick=2)[0])    # not applied twice
    print("too early   ", ledger.resolve(second, bit=0, tick=1)[0])   # before its due tick
    print("other scope ", ledger.resolve(Receipt("game-8/search-0", 0, 0), bit=1, tick=3)[0])
    print("too late    ", ledger.resolve(third, bit=1, tick=50)[0])   # censored, not counted as wrong

    ledger.check()  # issued == open + applied + withdrawn + censored
    state, digest = ledger.state(), ledger.digest()
    ledger.close()

    # After a crash the journal gives back the same state.
    assert Ledger.recover(journal).digest() == digest
    print({name: count for name, count in state["counts"].items() if count})
    print("ok")
