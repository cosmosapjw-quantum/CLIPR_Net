"""Run independently from this directory. No packaging of study code required."""

import csv
from pathlib import Path

from clipr_net.locked import run_trial

from check import KINDS, SEEDS, np, read, summarize, t, torch


def main():
    torch.set_num_threads(1)
    here = Path(__file__).resolve().parent
    cells = read(here / "direct.xz")
    with (here / "summary.csv").open() as f:
        lines = csv.reader(f)
        next(lines)
        for expected, actual in zip(lines, summarize(cells), strict=True):
            assert expected[:2] == actual[:2]
            np.testing.assert_allclose(
                np.array(expected[2:], float), np.array(actual[2:], float), atol=1.1e-6
            )

    for s, k, m in [
        (7102, "mixed", "full"),
        (7107, "mux", "cnn"),
        (7108, "mixed", "mlp"),
    ]:
        rows = run_trial(s, k, m, "direct", steps=6)["rows"]
        decisions = np.array([list(bytes.fromhex(r["tables"])[:64]) for r in rows])
        score = 100 * sum(r["hits"] for r in rows) / 65536 - 0.25
        assert score == cells[s, k, m][0]
        np.testing.assert_array_equal(decisions[1:], cells[s, k, m][2])

    for kind in KINDS:
        for base in ("plain", "mlp"):
            d = np.array(
                [cells[s, kind, "cnn"][0] - cells[s, kind, base][0] for s in SEEDS]
            )
            half = t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            print(
                kind,
                "cnn minus",
                base,
                *(f"{x:+.3f}" for x in (d.mean(), d.mean() - half, d.mean() + half)),
            )


if __name__ == "__main__":
    main()
