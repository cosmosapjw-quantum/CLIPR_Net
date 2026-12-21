# Node records

P11 records the state at its publication attempt. GitHub subsequently published
[v1.0.0](https://github.com/cosmosapjw-quantum/CLIPR_Net/releases/tag/v1.0.0)
at 2026-12-21 10:48:15 UTC. See [the receipt](publication.json).
The original prepared text is historical evidence. The
[corrected text](v1.0.0_corrected.md) supersedes its interpretations.

The first production release was developed as twelve nodes, P0 to P11, in the
order of [docs/production_ko.md](../docs/production_ko.md). Each node has one
record in `nodes/`. A record says what the node had to establish, what would
have counted as failure, which commit and commands produced the evidence, and
what was found. Evidence files are named with their SHA-256.

```text
P0 baseline -> P1 contract -> P2 ledger ----> P4 conditional tests --\
                          \-> P3 model  ----> P5 execution cost ------> P6 comparison -> P7 search --\
                                                                                     \-> P8 QUARTZ ---> P9 candidate -> P10 audit -> P11 release
```

| Field | Content |
|---|---|
| `node`, `title`, `purpose` | what the node is for |
| `failure_conditions` | observations that would have failed it |
| `input` | commits and nodes it depends on |
| `commands`, `environment` | how the evidence was produced, and where |
| `evidence` | files with `sha256`; `tests/test_production_records.py` checks them. An item with `commit` names a file that a later node replaced and is read from that commit |
| `results`, `findings` | numbers and what they mean, negative results included |
| `scope` | what the evidence does not cover |
| `status`, `next`, `utc` | `passed`, `blocked` or `failed`; the nodes that may start |

## Resume or repeat

A new session starts from the records, not from memory:

1. `sha256sum --quiet -c SHA256SUMS` and `python -m pytest -q`.
2. Find the first node whose `status` is not `passed`, or whose evidence no
   longer matches its hash.
3. Run the `commands` of that node at the commit in `input`, compare with
   `results`, and only then continue with the nodes in `next`.

`release_1.0.0_github.md` is the text prepared for the GitHub release of 1.0.0;
the P11 record lists its attachments with their hashes.

A result that depends on time measured on one host, such as the capped design
of P6 or the latencies of P5 and P8, is evidence for that host. Repeat it as a
new measurement; do not expect the same bytes.
