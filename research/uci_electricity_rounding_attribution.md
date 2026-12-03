# CPU reconstruction attribution for frozen electricity models

The supplemental study reused the released 24-window closure panels at lengths 128 and 64, verified the release receipt and the full jittered input digest at each length, and used the locked calibration and weights. The panel includes the seven registered length-128 CUDA flags and one passing signed checkpoint. The same eight checkpoint conditions were evaluated at length 64. The study sampled an independent latent panel from the frozen prior with a single CPU generator seed, 24919. Each precision plan used the same latent draws cast to its declared storage precision.

[Executable audit](../experiments/uci_electricity_rounding_attribution.py) · [Raw numerical report](../experiments/results/stage_e_uci_electricity_v1/rounding_attribution.json)

## Physical chart

Write the pre-hyperbolic coordinates of the physical decoder as \(a=A^{T}y+b\) for the frozen normalized state \(y\). With reference scale \(s\), the physical output is \(x=s\sinh a\) coordinatewise. A normalized residual \(e\) produces \(d=A^{T}e\). The exact physical perturbation is

\[
\delta x_j=x_j(\cosh d_j-1)+\sqrt{s^2+x_j^2}\sinh d_j.
\]

The maximum first-order relative gain at coordinate \(j\) for a unit Euclidean normalized error is

\[
\frac{\sqrt{s^2+x_j^2}}{1+|x_j|}\|A_{:j}\|_2.
\]

The audit evaluated the three affine decoding operators separately on a basis in FP64. Their product reproduced the pre-hyperbolic coordinates to \(3.11\times10^{-15}\) at length 128. Its condition number was 370.18 and its spectral norm was 10.23. The initial spectral inverse had gain 9.94 on the constant Fourier mode and 0.296 on the Nyquist mode. The final scaled-relative hyperbolic derivative reached 244.11 at length 128 and 21.02 over the distinct sampled length-64 panel.

The largest length-128 CPU relative defect was \(3.3521\times10^{-4}\), on wall-time signed-pool seed 7349. The corresponding CUDA result was \(3.2036\times10^{-4}\). In the CPU window the first four Fourier modes held 51.7% of the normalized residual energy and virtually 100% after affine decoding. The normalized-to-pre-hyperbolic residual gained 6.03 in Euclidean norm. The 95th percentile across 256 fixed isotropic directions was 1.32. The constant mode alone contributed \(-3.3227\times10^{-4}\) kW of the \(-3.4583\times10^{-4}\) kW defect. Removing this component from the known residual reduces the predicted panel maximum to \(1.45\times10^{-5}\) in scaled-relative units. This last calculation requires the reference residual and measures sensitivity only.

## Selective arithmetic

All variants used the same frozen weights. Every operation receives an activation cast to its arithmetic precision. A separate storage control also casts after every operation. The paired maxima below aggregate the eight checkpoint conditions at length 128. Observed closure uses the maximum physical error divided by \(1+|x|\). Independent closure uses absolute latent error.

- FP32 learned flow and odds prefix gave \(3.3521\times10^{-4}\) observed and \(2.6822\times10^{-6}\) independent.
- FP64 learned feature shells gave \(5.2819\times10^{-5}\) observed and \(2.0720\times10^{-6}\) independent.
- FP64 learned contextual mixers gave \(2.8986\times10^{-4}\) observed and \(3.0994\times10^{-6}\) independent.
- FP64 learned flow with FP32 storage at every operation boundary gave \(2.3009\times10^{-5}\) observed and \(1.6689\times10^{-6}\) independent.
- FP64 learned flow with FP32 odds prefix gave \(8.6962\times10^{-6}\) observed and \(1.0268\times10^{-6}\) independent.
- FP64 odds prefix with FP32 learned flow gave \(2.3041\times10^{-4}\) observed and \(2.7418\times10^{-6}\) independent.
- FP64 throughout gave \(8.3205\times10^{-13}\) observed and \(7.9825\times10^{-14}\) independent.

With FP64 arithmetic throughout, a single FP32 cast at the normalized chart boundary gives \(1.7852\times10^{-6}\) observed closure. A single cast of the learned latent gives at most \(7.6220\times10^{-6}\). The original length-128 CPU odds prefix alone gives \(8.6962\times10^{-6}\). These controls, together with the repeated FP32 storage variant, isolate learned arithmetic as the strongest intervention on this CPU panel. The separate stage-depth report gives signed physical increments in their actual execution order at the full path's worst coordinate. Several increments cancel, so the sequence cannot identify a universal worst block.

The isolated Torch CPU path reproduced one of the seven threshold flags from fused CUDA, motivating a separate replay on the original device.

## CUDA replay at length 128

All 30 fitted checkpoints use the original 24 closure windows, precision-specific stage casts, and independently drawn latent states. The decomposed FP32 path reproduces all seven registered reconstruction flags, with maximum relative physical error \(5.71\cdot10^{-4}\). Promoting the four learned feature transforms to FP64 raises the passing count from 23 to 30 and reduces the worst relative physical error to \(9.18\cdot10^{-5}\). The odds prefix and contextual mixers still evaluate in FP32. Promoting the mixers alone passes 25 of 30, with maximum \(5.08\cdot10^{-4}\). Using FP64 for the complete learned flow with FP32 storage at each stage passes all rows at \(6.46\cdot10^{-5}\). Keeping the prefix in FP32 and the entire learned flow in FP64 yields \(1.14\cdot10^{-5}\).

On the representative signed checkpoint with the largest original relative error, timings are CUDA graph device-event medians for the 24-window normalized-state batch. Feature-only promotion changes encoding time from 2.058 to 2.120 ms and decoding time from 1.868 to 2.113 ms. Full FP64 takes 2.947 and 3.014 ms. The timers include the prefix, learned map, stage casts and accumulated logdet. The fixed CPU physical chart is outside the timers. This is post-release validation on fixed windows and fitted weights. It leaves wider-device and distribution-level reconstruction guarantees open. [CUDA round-trip code](../experiments/uci_electricity_mixed_cuda_audit.py) · [Numerical and timing archive](../experiments/results/stage_e_uci_electricity_v1/mixed_cuda_roundtrips.json)
