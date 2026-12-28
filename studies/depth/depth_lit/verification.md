# Primary-source verification for finite-time search

Read on 28 December 2026. References identify antecedents and scientific limits. They provide no evidence for a Quartz effect. The labels here refer to the proposed bibliography.

| Claim in the text | Primary source and location | Scope |
|---|---|---|
| qdsimple | [Tolpin and Shimony, AAAI 2012](https://ojs.aaai.org/index.php/AAAI/article/download/8126/7984), abstract and introduction. [arXiv mirror](https://arxiv.org/abs/1207.5536). | The objective of the root selection differs from cumulative reward. Does not make game values directly observable. |
| qdmeta | [Hay et al., UAI 2012, pp. 344–353](https://proceedings.mlr.press/r10/hay12a.html), abstract and [author PDF](https://people.eecs.berkeley.edu/~russell/papers/uai12-meta.pdf). | The cost of deciding whether to compute is part of the metareasoning problem. |
| qdunprune | [Chaslot et al., 2008](https://doi.org/10.1142/S1793005708001094), [author PDF](https://dke.maastrichtuniversity.nl/m.winands/documents/pMCTS.pdf), conclusions and comparison with progressive widening. | Progressive restriction and restoration of branching is established. A frozen restricted list does not admit additional branches during search. |
| hubert, already in base article | [Hubert et al., ICML 2021, PMLR 139, pp. 4476–4486](https://proceedings.mlr.press/v139/hubert21a.html), abstract. | Sampled planning in a complex action space. No correspondence between a deterministic list and the paper's sampling corrections is assumed. |
| qdgumbel | [Danihelka et al., ICLR 2022](https://openreview.net/pdf?id=bERaNdoegnO), Sec. 3.4 and Fig. 1. | Without-replacement candidates with staged visits in a fixed simulation budget. Errors in estimated values matter. |
| qdanytime | [Sagers, Winands and Soemers](https://arxiv.org/abs/2411.07171), abstract. | Handling unknown interruption time in staged allocation has a direct precedent. The text claims neither a wall-time bound nor superiority over that algorithm. |
| qddepth | [Mastrogiuseppe and Moreno-Bote, Scientific Reports 12, 10411 (2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9213460/), abstract, Fig. 1 and model. | Their positive depth result is conditional on a random tree and allocation model. The exception for poor environments at low capacity is important. |

The breadth and depth quantities in the proposed section are reference diagnostics, not claimed new indices or measured engine results. If the engine stores only maximum depth or root visits, record the distinction. An on-time path and a timely game response can differ because of communication and finalization. Count requests with late responses in the primary scoring rule. A generic board interface still needs a declared information model and payoff perspective.
