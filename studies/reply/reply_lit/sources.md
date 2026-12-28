# Prior art and claim limits

Reviewed against the 28 December 2026 integrated study. Its existing reference qdmeta is reused. New references identify precedents for the mechanism. No literature result was used as a numerical observation in Quartz.

| Key | Primary source and location | Relevance and limit |
|---|---|---|
| qrdrake | [Drake 2009](https://journals.sagepub.com/doi/10.3233/ICG-2009-32404), journal abstract | Dynamic playout bias toward successful responses to the last move in Go. A useful reply history does not estimate a change in the root recommendation. Only the public abstract and bibliographic data were used. |
| qrlim | [Lim and Lee 2006](https://cdn.aaai.org/AAAI/2006/AAAI06-160.pdf), Lemma 1 and Theorem 1, p. 1021 | Monotonicity under separate pruning of Max or Min nodes and effect on ranks. The sign asymmetry is established prior work. The guarantees are about minimax values. |
| qrrank | [Lim and Lee 2006](https://cdn.aaai.org/AAAI/2006/AAAI06-161.pdf), pp. 1026, 1028 | RankCut uses offline frequencies conditional on ordering and search features to assess whether later moves can improve a score. Low probability can trigger a reduced-depth search. This closely anticipates inexpensive statistical screening. |
| qrtrap | [Ramanujan, Sabharwal and Selman 2010](https://ai2-website.s3.amazonaws.com/team/ashishs/AdversarialSpaces.pdf), abstract and empirical discussion | Shallow traps that a sampling procedure can miss in chess. No inference about their prevalence in other rulesets. |
| qrhybrid | [Baier and Winands 2013](https://dke.maastrichtuniversity.nl/m.winands/documents/paper%2049.pdf), abstract and experiments, [publication record](https://cris.maastrichtuniversity.nl/en/publications/monte-carlo-tree-search-and-minimax-hybrids/) | Shallow minimax within MCTS. The DOI identifies the paper regardless of pagination used by a conference index. |
| qrrussell | [Russell 1990](https://arxiv.org/pdf/1304.1133), p. 436 and following analysis | Estimates the benefit of additional individual successors with incomplete expansion in Othello. The conference paper predates its online deposit in 2013. |
| qdmeta | [Hay et al. 2012](https://proceedings.mlr.press/r10/hay12a.html), abstract, existing reference | General Bayesian computational decisions. A one-step estimate need not optimize a sequence of inspections. |
| qrbatch | [Shperberg, Shimony and Felner 2017](https://proceedings.mlr.press/r15/shperberg17a.html), abstract | Batch perfect information at frontier nodes. Joint value is not generally additive. |
| qrstatic | [Sezener and Dayan 2020](https://proceedings.mlr.press/v124/sezener20a.html), abstract and introduction | Later choices and subsequent computations enter computation value. Asymptotic assumptions do not certify strength under a short clock. |

The interval calculation is a direct derivation for this diagnostic, conditional on an incumbent chosen under a tie priority. The numerical experiment is a finite deterministic control. Its nominal units are quarter-points. Counts across interval boxes are combinatorial counts, with no presumed law over positions.
