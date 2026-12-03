# Fused contextual companion frame

The implementation replaces the local quaternion, coordinate, and torus-guard calculation in the contextual-frame layer. The attention readout, invariant signature, scalar maps, character half-turns, log-determinant formula, and outer charts retain their existing mathematical definitions. The class uses the existing fused character action after the prefix kernel and a separate four-dimensional transpose application for the displacement.

## Forward map

For each token pair and band, let $x\in\mathbb R^4$ be the companion coordinates, $p\in\mathbb R^6$ the frame logits, $g$ the incoming guard, and $C\in SO(4)$ the shared or band-specific core matrix. Define $e=\mathbf1_{\lVert x\rVert_\infty\le1}$, $v=ex$, and
\[
q_i=\frac{(1,c\tanh p_i)}{\lVert(1,c\tanh p_i)\rVert_2},\qquad
Q=C L(q_1)R(q_2),\qquad w=vQ ,
\]
where $p_i\in\mathbb R^3$, $c>0$, and $L,R$ denote quaternion left and right multiplication. The code uses the signs and XOR index of the Hamilton basis. Computation of $C$ and its input derivative retain the ordinary PyTorch graph.

For the first and second coordinate planes let $U_i$ be their coordinate index sets. Let
\[
E_i=\sum_{k\in U_i}w_k^2,\qquad
P_{ji}=\sum_{k\in U_i}Q_{jk}^2,\qquad
A_j=P_{j1}E_1,\quad B_j=P_{j2}E_2 .
\]
With $m=1-\mathrm{guard\_inner}^2$, $G_j=1-A_j-B_j$, $T_j=G_j^2-4A_jB_j$, and $H(s)=t^2(3-2t)$ for $t=\min(1,\max(0,s))$, the guarded gate is
\[
\alpha = ge \prod_{j=1}^4 H(G_j/m)H(T_j/m^2).
\]
The resulting triplet is $(w,\alpha,Q)$. The character map takes $(w,\alpha)$, its separate angular logits and a direction. The final displacement is multiplied by $Q^\mathsf T$, and the character log-determinant is returned as before. Each kernel reads its own row or the broadcast static core. Global dependence enters through the unchanged attention readout before the kernel.

## Reverse-mode differentiation

For each face define $h_j=H(G_j/m)H(T_j/m^2)$. With the adjoint $\bar\alpha$ supplied by the character kernel, the face adjoint is $\bar h_j=\bar\alpha ge\prod_{i\ne j}h_i$. The product over the other three faces handles exactly zero factors. The cubic clamped polynomial has derivative zero at both endpoints. Therefore
\[
\begin{aligned}
\bar T_j&=\bar h_j H(G_j/m)H'(T_j/m^2)/m^2,\\
\bar G_j&=\bar h_j H(T_j/m^2)H'(G_j/m)/m+2G_j\bar T_j,\\
\bar A_j&=-\bar G_j-4B_j\bar T_j,\qquad
\bar B_j=-\bar G_j-4A_j\bar T_j .
\end{aligned}
\]
Use $\bar A_{j1}=\bar A_j,\bar A_{j2}=\bar B_j$ to express the two planes together. The upstream adjoints accumulate the following contributions.
\[
\begin{aligned}
\bar w_k&\mathrel{+}=2w_k\sum_j P_{ji}\bar A_{ji},&&k\in U_i,\\
\bar Q_{jk}&\mathrel{+}=2Q_{jk}E_i\bar A_{ji}+v_j\bar w_k,&&k\in U_i,\\
\bar x&=e\bar wQ^\mathsf T,\qquad
\bar g=\bar\alpha e\prod_j h_j.
\end{aligned}
\]
The $\bar Q$ input also includes the dechart contribution from the transposed matvec. Mask $e$ is detached in both implementations. At the cube boundary the action is the identity by the torus guard and the inward first-order gate contributions vanish. The prefix outputs alone include the masked coordinate $w$.

For $M=L R$ and $Q=C M$, $\bar C=\bar Q M^\mathsf T$, $\bar M=C^\mathsf T\bar Q$, $\bar L=\bar M R^\mathsf T$, and $\bar R=L^\mathsf T\bar M$. The component adjoints of quaternion multiplication are the Frobenius products with the four constant Hamilton multiplication matrices. For either quaternion, write $u=(1,c\tanh p_i)$ and $q=u/\lVert u\rVert$. The three vector component adjoints are
\[
\bar p_i
=c(1-\tanh^2 p_i)
\odot \left[\frac{\bar q-q(q^\mathsf T\bar q)}{\lVert u\rVert}\right]_{1:4}.
\]
The CUDA backward recomputes the small forward intermediates from the stored inputs. PyTorch reduces the broadcast core gradient and propagates it to any trainable core parameters. The CUDA path supports first-order reverse mode. CPU, unsupported tensors, and functorch transforms use native differentiable operations.

## Validation and timing

- On the RTX 4050 Laptop GPU, the isolated prefix matched native FP64 to a maximum absolute error of $5.56\times10^{-16}$ for outputs and $5.17\times10^{-13}$ for adjoints. The corresponding FP32 differences were $4.18\times10^{-7}$ and $5.55\times10^{-4}$. Inputs included partially active guards and inactive rows at or outside the cube.
- For the complete CUDA contextual layer in both directions, the maximum FP32 state, log-determinant, and adjoint errors were $1.20\times10^{-7}$, $1.20\times10^{-7}$, and $4.77\times10^{-7}$. The FP64 maximum across these metrics was $8.89\times10^{-16}$.
- With the four-block first-order MNIST architecture, the captured same-weight replay at batch 64, 49 tokens, and width 16 improved median optimizer-step time from 5.934 to 4.330 ms over seven paired windows, a 27.0% reduction. Relative discrepancies across states, log-determinants, and parameter and input derivatives were below $6.46\times10^{-8}$.
- The standalone eager local second-order character timing at shape 64 by 4 by 24 improved from 1.974 to 0.825 ms forward and from 1.862 to 0.845 ms inverse. Forward with backward increased from 5.841 to 7.236 ms. The eager timing includes host launch overhead and is for one layer and a different character order from the captured optimizer benchmark.

## Thin guard counterexample in floating point

Take $x=(1,0,0,0)$ and let $Q$ rotate coordinates 0 and 2 through angle $\vartheta$. For those two output coordinates the torus maximum is $\cos^2\vartheta+\sin^2\vartheta=1$. The exact discriminant of the corresponding face is zero. In floating point the two terms in $G_j^2-4A_jB_j$ can round differently. Their absolute difference is divided by $m^2$. A positive arithmetic error on the scale of $m^2$ can activate the gate, and recomputing the gate from the displaced state can yield a different value in the inverse.

On a 256-point CPU angle sweep from 0.35 to 1.22 radians, the registered margin $m=0.2775$ gave maximum FP32 displacement $9.07\times10^{-13}$. Using $m=10^{-3}$ and $m=10^{-4}$ produced roundtrip errors $5.63\times10^{-3}$ and $6.10\times10^{-2}$ respectively. FP64 also failed at $m=10^{-8}$ with roundtrip error $6.05\times10^{-2}$. The inherited torus profile and the new CPU fallback agreed bitwise on their gate values in this fixture. This limits finite-precision claims for both backends. The sweep provides no uniform safety threshold for untested inputs or margins.

## Reproduction

Run `python -m experiments.fused_contextual_frame_checks` to validate the FP64 native fallback and compile both CUDA precisions offline for SM89. Set `TRITON_INTERPRET=1` in a separate process to audit the Triton prefix implementation with interpreted arithmetic and NumPy transcendental shims. Set `FIT_CONTEXTUAL_CUDA=1` to measure the CUDA backend. The optimizer benchmark uses the four-block registered MNIST architecture, identical starting weights, and synthetic training-shaped input with captured updates. Its timings measure the same map at one shape and do not determine comparative likelihood.

Run `python -m experiments.fused_contextual_frame_guard_check` to reproduce the thin guard sweep.
