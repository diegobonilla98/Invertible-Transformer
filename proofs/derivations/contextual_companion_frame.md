# Contextual companion axes from a recoverable readout

The original aligned chart uses a recovered signature \(I\) containing visible anchor directions, scalar chart gates and tapered companion tails. Its scalar spline \(S_I\) preserves \(I\). In the new angular stage, the same noncausal attention readout provides the scalar tables, four angular center coordinates, and six frame logits per band and token pair. The logits are bounded by a scaled tanh and split into two three-vectors. The [learnable quaternion chart](learned_companion_frame.md) turns these into an orientation-preserving \(4\times4\) matrix \(Q_j(I)\) and multiplies it by an optional per-band core. This stage leaves the original spline chart and signature unchanged.

A checkpoint-compatible initialization copies the old scalar and angular readout rows and sets the six frame rows to zero. At that initialization the contextual quaternion factor equals identity. The same scalar/center weights, matching, guard, and per-band core reproduce the static angular-frame model.

## Support and recovery

On paired companion \(v_j\) in the original normalized chart, set \(w_j=Q_j(I)^\top v_j\). For the two planes of \(w_j\), write \(r_1,r_2\) for their radii. Let \(a_{i1},a_{i2}\) be squared norms of the restrictions of row \(i\) of \(Q_j(I)\) to the two planes. Over all phases at these radii, original component \(i\) has maximum magnitude

\[
\sqrt{a_{i1}r_1^2}+\sqrt{a_{i2}r_2^2}.
\]

Put \(A_i=a_{i1}r_1^2\), \(B_i=a_{i2}r_2^2\), \(M_i=1-A_i-B_i\), and \(D_i=M_i^2-4A_iB_i\). The entire torus is inside the open original unit cube exactly when \(M_i,D_i>0\) for all rows. Use the same polynomial product of smoothed tests for \(M_i,D_i\) as the static torus guard. This guard has zero value and first derivative at its support boundary. The original character or mixed-harmonic move preserves both radii, so its support guard also stays unchanged. Its companion output is returned by multiplication with \(Q_j(I)\).

Any moving companion stays inside the original inner cube throughout its complete phase orbit. All its original tapered tails are therefore zero before and after the move. The angular stage holds all anchors fixed. Any inactive band or band outside the original cube is copied. Consequently every input to the contextual signature is unchanged, so the complete attention readout and \(Q_j(I)\) are exactly recoverable. This uses the support construction and therefore does not assume that contextual axes are themselves invariants independently of their construction. Both directions use the same learned maps. The inverse first applies the opposite-sign angular action in the recovered frame, then the original inverse spline. No side information is required.

## Ambient determinant

On an open region where each companion is either in the original inner cube or outside its closure, list all anchor coordinates and all exterior companions first. These variables are fixed by the angular stage. The signature depends only on these coordinates because inside the cube the gate depends on the fixed anchor and the companion tails vanish. Thus every interior companion uses a fixed \(Q_j(I)\) and fixed predicted centers when taking derivatives within its moving block. The derivatives through context, frame readouts and the angles' response to exterior companions lie in the off-diagonal block.

Conjugation by the orthogonal frame leaves the determinant of each companion action equal to its character determinant at \(w_j\). The torus support taper depends on the two unchanged plane radii; differentiation of the taper enters the radii-to-angles block. Polar volume factors cancel within each angular stage. The resulting ambient logdet of the complete block is

\[
\sum_j \left[d\,\Delta\lambda_j+\log\det DS_{I,j}
+\ell_{H,j}(w_j)\right],
\]

where \(\Delta\lambda_j\) is the original anchor log-radius increment, \(DS_{I,j}\) is the diagonal scalar-spline Jacobian computed at fixed signature in normalized chart coordinates, and \(\ell_{H,j}\) is the original angular stage logdet with the new support taper. The inverse evaluates these in reverse order. At a face of the original cube, the safe orbit forces zero taper, and the smoothed test gives the matching first derivative. At inner torus boundaries and vanishing plane radii, the original radial profiles and the added taper give the same regularity as the separate native chart and character proofs. This extends the determinant across those seams.

Relative to the static learned frame, the new computation adds six readout entries and one width-four quaternion contraction per pair-band, a width-four frame change and its adjoint, and an invariant support gate. The existing dense signature attention and scalar builder are reused. The actual captured GPU cost of the new frame controller is a separate measurement.

## Independent numerical intervention

At fixed recipient input, a controlled noncausal readout sets both queries and keys to zero. Its value channels include a constant nonzero component used for the angular center and a variable component from the visible first coordinate of the remote anchor. All scalar tables are zero. Changing only the remote pair's anchor leaves the recipient coordinates, signature and angular center fixed. Its learned frame changes by 0.16944 in Frobenius norm. Its physical output moves by \(8.66\times10^{-4}\), and the corresponding donor-to-recipient Jacobian block has norm \(8.06\times10^{-4}\). This mechanism survives without changing the amount or center of the quotient warp.

In four FP64 complete-layer audits including two bands and an odd length, the maximum forward determinant discrepancy against full autodiff was \(6.54\times10^{-16}\). Both independent inverse loops had error below \(5.34\times10^{-17}\), and the largest directional finite-difference discrepancy on the six contextual frame rows was \(2.64\times10^{-10}\). In the intervention the output signature matches within \(1.11\times10^{-16}\) and the recomputed readout matches to rounding. Zero-frame warm starts reproduced the static baseline exactly in both directions. These are CPU checks on controlled inputs. [Implementation](../../src/candidates/contextual_companion_frame.py) · [Executable checks](../../experiments/contextual_companion_frame_checks.py) · [Raw evidence](../../experiments/results/contextual_companion_frame_checks.json)
