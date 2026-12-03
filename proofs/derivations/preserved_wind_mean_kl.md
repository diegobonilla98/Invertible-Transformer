# Exact marginal obstruction for fixed-mean detail

Let (S(x)=N^{-1}sum_{i=1}^N x_i) be the raw physical vector mean. The fixed-mean pair map preserves the sum within every updated pair, leaves unmatched tokens fixed, and therefore preserves (S) under arbitrary fixed pair relayouts and finite compositions. Conjugation by a common scalar leaves the same equality. The complete corrected physical generative distribution is (P_T=(T^{-1})_# P_0), where (P_0) is the already fitted density inherited from the downstream flow and (T) is the prewhitening correction. Since (Scirc T^{-1}=S),
[
 S_#P_T=S_#P_0.
]
For any physical target distribution (Q), the actual KL satisfies
[
 D(QVert P_T) ge D(S_# QVert S_# P_0).
]
This follows from KL data processing and extends to (+infty). It also applies to every further finite binning of (S). Under common domination and existence of the conditional laws, the chain rule gives the sharper equality
[
D(QVert P_T) =
D(S_# QVert S_# P_0)
 + mathbb{E}_{ssim S_#Q}ig[D(Q(cdotmid S=s)Vert P_T(cdotmid S=s))ig].
]
Consequently contextual detail transport may improve likelihood while leaving a physically meaningful component of its error untouched. A correction that preserves mean in the already-whitened representation generally preserves a different statistic in physical data, so this exact physical marginal statement is confined to the prewhitening arms. A coarse or joint physical map that changes raw mean removes the theorem's premise.

The prospective diagnostic calibrates a fixed Cartesian grid of marginal quantile bins from frozen generated windows, estimates its cell law from independent frozen draws, and compares it with the empirical site distributions using symmetric Jeffreys smoothing. Coarse-cell empirical estimates describe the realized sample and are not confidence bounds for the unknown target KL. Tied latent generation checks the exact law by pairing samples before and after each fitted correction. [Diagnostic implementation](../../experiments/noaa_coherent_mean_marginal.py)
