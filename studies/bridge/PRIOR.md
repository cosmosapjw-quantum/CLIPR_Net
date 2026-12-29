# Prior work and the scope of the comparison

The relevant question is whether a new observation changes what a completion can predict. A table may contain previously unseen pairs even after every row and every column has appeared. A completion guarantee then depends on which counts, entries and structural constraints are available before the decision.

## Evidence from primary sources

1. Attila Kuba, [Reconstruction of unique binary matrices with prescribed elements](https://cyber.bibl.u-szeged.hu/index.php/actcybern/article/view/3443), *Acta Cybernetica* **12**, 57–70 (1995). Theorem 3.1 in the [full text](https://acta.bibl.u-szeged.hu/12542/1/cybernetica_012_numb_001_057-070.pdf) characterizes uniqueness by absence of a switching chain in free positions. In the bipartite representation these positions form an alternating cycle. Theorem 4.1 and the reduction in Section 4 also anticipate propagation by forcing residual rows and columns. This is direct precedent. The reduction concerns exact feasible counts and exact prescribed entries. If a noisy reading is treated as an exact entry, the true matrix may be removed from the feasible set.

2. Carly Bodkin, Anita Liebenau and Ian M. Wanless, [Most binary matrices have no small defining set](https://doi.org/10.1016/j.disc.2020.112035), *Discrete Mathematics* **343**, 112035 (2020). A defining set supplies entries that single out a given matrix at fixed margins. The authors derive bounds for typical matrices under stated asymptotic hypotheses. A certificate selected with knowledge of the matrix can be easier to give than to find from observed cells. The random dense matrix result does not price an extra observation in a specified sparse mask.

3. Nikhil S. Mande, Swagato Sanyal and Viktor Zamaraev, [Complexity of learning matchings and half graphs via edge queries](https://arxiv.org/abs/2507.03151v2), preprint (2026 revision). For a completely hidden bipartite perfect matching of size n, a noiseless membership query costs one and the deterministic worst case requires n(n−1)/2 queries. Once a known mask has reduced all uncertainty to disjoint alternating cycles, a single noiseless measurement fixes each remaining orientation. These counts charge different initial information.

4. Xi Chen, Qihang Lin and Dengyong Zhou, [Statistical Decision Making for Optimal Budget Allocation in Crowd Labeling](https://www.jmlr.org/papers/v16/chen15a.html), *JMLR* **16**, 1–46 (2015). Their finite budget problem uses a Bayesian decision process to allocate paid labels sequentially. When each uncertain component contains just one unknown orientation, repeated observations can be viewed as labelling a binary task. Component sizes, the loss on the uninspected entries, pending replies and the cost of computation must be specified separately in the present application.

5. Eliya Nachmani, Elad Marciano, Loren Lugosch, Warren J. Gross, David Burshtein and Yair Beery, [Deep Learning Methods for Improved Decoding of Linear Codes](https://doi.org/10.1109/JSTSP.2017.2788405), *IEEE Journal of Selected Topics in Signal Processing* **12**, 119–131 (2018), [author manuscript](https://arxiv.org/abs/1706.07043). Learning message weights and reusing parameters across iterations are established techniques. Integer margins carry more information than parity checks. A zero sum and a sum of two on two binary entries have identical parity but force opposite assignments. A decoder iteration consumes computation and supplies no independent channel observation.

## What the experiment can test

The switching criterion, reductions by forced entries, adaptive label allocation and trainable propagation all have precedents. A narrower contribution is a controlled comparison of how much error is removed by propagating already determined consequences and how much is removed by paying to resolve a missing orientation. Measure both changes on withheld pairs. An accuracy increase on directly inspected entries alone need not transfer to their partners.

Three qualifications matter for interpreting this comparison.

* If row and column roles are defined by their complete responses, verify distinct profiles or explicitly define the supplied identities. A new coordinate pair can otherwise duplicate a known role pair.
* Equiprobable independent orientations require a conditional symmetry of the generator given all public information, including the mask and any selection of examples. Conditioning on distinct rows can couple orientations. An exact binary count of completions alone does not establish a uniform posterior.
* An implementation can infer a forced value by iteration even when a direct algorithm can compute the same value. Report the direct algorithm, the information it receives, the external reads and the measured time. Neither the cycle theorem nor prior neural decoding results imply a speed advantage.

The references delimit priority for these mechanisms. They do not establish a first use of any combination.
