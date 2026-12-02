# Limit on precise selection with uniformly bounded dense attention

Let a query attend to \(m\) tokens with logits in \([-L,L]\). For each key its normalized softmax weight is at most

\[
\frac{1}{1+(m-1)e^{-2L}}.
\]

The denominator divided by that key's own unnormalized score contains the key's contribution one and at least \(e^{-2L}\) per other key. Thus a dense, unmasked query with fixed \(L\) gives each fixed key \(O(1/m)\) weight as \(m\) grows. If scores arise from dot products of \(w\) coordinates bounded by one and the \(1/\sqrt w\) convention, \(L\le \sqrt w\). A necessary condition for some key to get weight \(\epsilon>0\) is \(2\sqrt w \ge \log((m-1)\epsilon/(1-\epsilon))\). This is only a necessary condition, since score matrices also share the realized query and key representations.

For normalized linear attention with nonnegative query coordinates and key coordinates in \([c,C]\), \(0<c\le C\), all unnormalized scores lie in \([c\|q\|_1,C\|q\|_1]\). A key's weight is therefore at most \(C/(C+(m-1)c)\). Likewise if the implemented kernel is \(1+\alpha q^\top k\) with \(|\alpha q^\top k|\le1/2\), the fraction is at most \(3/(m+2)\). These statements apply to the bounded signed and positive kernels used in the prototypes, on the number of unmasked competitors.

The bounds constrain a single normalized attention mass. They do not prove that the entire learned stack cannot recover a distant token. Recipients can receive other input paths such as pair actions, shared maps, or composed routing. Damping constants and readout weights also matter. Sparse masks or length-adaptive logits change these premises. Hard scalar sorting solves individual routing in a different way, with its own illustrated distortion trade-off.
