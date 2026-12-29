# B. Pre-query response fields

R1. Can a shared trainable summary recover four responses from paired raw observations with only one labelled coordinate per bag? Test on fresh bags without the incident means supplied before.

R2. Zaheer et al., https://arxiv.org/abs/1703.06114 §2.2 motivate additive features for simultaneous permutation invariance. Their countable theorem cannot settle capacity here (Wagstaff et al., https://proceedings.mlr.press/v97/wagstaff19a.html). Kim et al., https://arxiv.org/abs/1610.04325 §2 motivate low-dimensional bilinear interactions. Reuse A's moment control.

R3. The field is a vector of responses under alternate queries, not independent labels. Neither cue nor query enters the encoder. Reserve r for the cheap alternative. Pair membership is known. A product architecture gives a strong bias, tested against a generic MLP.

R4. F = n^(-1/2) sum phi(x_i,y_i), L = D F, d=sign L_j. Generic phi is a 16 to 64 to 8 MLP with SiLU between affine layers and a linear 8 to 4 lift. Structured phi = vec((P x_i)(Q y_i)^T), learned projections of width three. Uncompressed direct phi = vec(x_i y_i^T). Include A's empirical uncompressed response moment and a generic three-wide bottleneck at equal sample size.

R5. E[Y|bag,j]=a sign <H,W_j> before the cheap sign. Minimizing expected log(1+exp(-YL_j)) in arbitrary logits gives tanh(L_j/2)=a s_j. Uniform queries make single-coordinate risk one fourth the sum of risks. A simultaneous field can be trained on one label per bag. Structured scores compile to W'_j=P^T D_j Q, so a direct bilinear map can represent them. The unconstrained loss minimum may be unattainable.

R6. The cue alone scores .6 with no summary. Audit latent signs on unrequested coordinates after sealing. Scrambling partners changes products while retaining marginals. A narrow affine lift may miss a rare orthant with little aggregate loss. No neuron names are inferred.

R7. Wolfram evaluation of the four-plane region bound yields 1,5,11,15,16 for dimensions 0 to 4. A saw all 16 patterns. At a=.7, agreement q gives accuracy .15+.70 q and beats .60 iff q>9/14. Verified symbolically and by enumerating the 16 sign patterns.

R8. A positive disruption gap plus agreement diagnoses use of partners. Test simultaneous permutation as a positive control. Require same inputs, separate access and CPU controls. Do not infer a unique law.

R9. Six paired worlds 81100 to 81105. Fit on six items, score 8192 fresh bags per seed at six and twelve items. Sample panel 256 updates of 128. Additional timed runs target two CPU seconds per seed per neural method including one main panel with cumulative correction. No padding. The moment control uses the fixed sample. Paired t intervals are descriptive.

R10. Freeze generic eight-wide and projected predictors from timed runs for D regardless of ranking. No test tuning. Transfer parameters, fresh random seeds and public information only.
