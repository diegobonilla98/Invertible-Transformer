# Exact scalar warp and fused derivatives

The scalar primitive of the [signed curved layer](signed_fibre_transport.md) is \(y=H_t(x)=\operatorname{arsinh}(e^t\sinh x)\). The logarithmic slope at fixed \(t\) is \(L=t+\log\cosh x-\log\cosh y\). Differentiating \(\sinh y=e^t\sinh x\) shows that the slope in \(x\) is \(e^L\), and the derivative in \(t\) is \(\tanh y\). Thus for input adjoints \(b_y,b_L\), use

\[
\begin{aligned}
b_x&=b_y e^L + b_L(\tanh x-e^L\tanh y),\\
b_t&=b_y\tanh y+b_L\operatorname{sech}^2 y.
\end{aligned}
\]

There is a single formula for the forward and inverse because \(H_t^{-1}=H_{-t}\). Both adjoints include the dependence of the logdet on the state and conditional time. Use \(\operatorname{sech}^2 y=4e^{-2|y|}/(1+e^{-2|y|})^2\) in the tail. This avoids subtracting two nearly equal values when \(\tanh y\) is close to one.

For \(|x|\leq16\), evaluate the bounded central expression directly and form the log slope by separating the absolute-value difference and the two \(\log(1+e^{-2|\cdot|})\) terms. For larger magnitudes use the scaled representation in the [scalar derivation](signed_fibre_transport.md). In that branch the difference of magnitudes is the negative of the computed increment, so it remains accessible even when adding it to the large input rounds away. The exact zero-time formula returns the input and zero logdet, with the same analytic derivative in the time parameter. Each point uses constant work and the captured backend groups adjacent points to a single dispatch.

The CUDA implementation saves the input, mapped state, and log slope for the adjoint. Its custom backward supplies first derivatives. The native implementation remains available for higher derivatives and CPU execution. The floating-point agreement checks cover both signs, zeros, nonidentity learned parameters, the central boundary, and magnitude \(10^{25}\) in the scalar comparison. The four-layer tests include non-power-of-two lengths, both composition directions, and full parameter gradients. [Implementation](../../src/architectures/fused_hyperbolic_scaling.py) · [Numeric agreement](../../experiments/results/stage_e_curved_signed_wind_v1/backend_parity.json)
