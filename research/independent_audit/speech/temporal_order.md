# What the acoustic likelihood comparison can distinguish

The official speech release has different speakers in its training and test files. The secondary order diagnostic was specified using only the format and the eligible training count. Both Gaussian means and factors were sealed before scoring held coefficients. Every model used the same central eight frames, retained MFCC indices 1–12, training-only standardization and original-unit Jacobian. The test included 2,198 eligible utterances from the 22-speaker release. There is one window per eligible utterance. [Secondary protocol](order_control_protocol.md) · [Data source](https://doi.org/10.24432/C52C9Q)

| Model | Held nats per coefficient | After permuting the same eight frames |
|---|---:|---:|
| Train-only diagonal Gaussian | 1.256473 | 1.256473 |
| Exchangeable Gaussian | 0.857852 | 0.857852 |
| Order-aware Gaussian | 0.628953 | 1.720493 |

The unrestricted Gaussian uses a mean for each frame position and a 96-by-96 covariance. The exchangeable Gaussian constrains the mean to be shared, the same-frame covariance blocks to agree, and all distinct-frame covariance blocks to agree. Those parameters come from permutation-averaged training moments. Both covariances add the same 0.001 diagonal ridge. Allowing position and lag to matter reduced held NLL by **0.22890 nats per coefficient** between these two Gaussian controls. Shuffling frames raised the unrestricted Gaussian's loss by 1.09154. The full model also has more fitted coefficients. This measures the cost of a specific restriction in these estimators, rather than a lower bound estimated for every exchangeable flow. [Raw Gaussian scores and per-digit contrasts](order_control_results.json) · [Training-only factors](gaussian_seal.json)

All three neural arms in the primary pilot share parameters over frame positions and read no position encoding. If \(P\) permutes frames, their complete map satisfies \(F(Px)=PF(x)\). The common Gaussian base is permutation-invariant, and equivariance gives \(DF(Px)=P\,DF(x)\,P^{-1}\). Therefore \(p_F(Px)=p_F(x)\) for every permutation. On a 37-utterance source-spanning fixture from each of the 12 fitted models, the largest NLL change under the prescribed permutation was \(4.45\times10^{-16}\) nats per coefficient. This explains a limitation shared by candidate and coupling. The coupling advantage *within* that class remains a separate result.

More generally, on this Euclidean token space let \(\bar p(x)=|G|^{-1}\sum_{g\in G}p(gx)\) for a finite group of volume-preserving frame permutations. For invariant model densities \(q\) and finite divergences,

\[
 D_{\rm KL}(p\|q)=D_{\rm KL}(p\|\bar p)+D_{\rm KL}(\bar p\|q).
\]

Split the log-density ratio at \(\bar p\). Since \(\log(\bar p/q)\) is invariant, integration against \(p\) or \(\bar p\) gives the same answer. The first term is an irreducible population cost for exchangeable models; its value is unknown for the actual speech distribution. A more competitive acoustic comparison would need temporal structure shared by both arms. These 22 test speakers have now informed that design decision.
