# Unanchored recovery of both cycles within known banks

Take two labeled physical banks of \(m\) complex planes, with even \(m\ge6\). Their hidden cycle orders are \(f_i\) and \(g_i\), indexed modulo \(m\), with unknown initial chirality \(\eta\in\{-1,1\}\). Conditional on the radii, assume the phase density of the [banked cycle teacher](extensive_phase_cycle_teacher.md), namely a product of Poisson factors with centers \(A_i(r)\) on the rows

\[
K_i=(e_{f_i}-e_{f_{i-1}},\ \sigma_i(e_{g_i}-e_{g_{i-1}})),
\qquad \sigma_i=\eta(-1)^i .
\]

The centers have modulus below one. Let \(u,v\) denote physical phasors multiplied by arbitrary radius-only factors in \([0,1]\). Write \([b]_+=b\) and \([b]_-=\overline b\), so reversing a weighted contrast conjugates it. The sample comprises independent jointly observed windows from one fixed hidden layout. Use a fixed finite collection of radial strata from an independent calibration pilot.

## Screening both cycles without an anchor

At fixed radii the density's Fourier support is contained in the integer row lattice \(K^\top\mathbb Z^m\). In hidden cycle coordinates the two physical entries at index \(j\) of \(K^\top h\) are

\[
(h_j-h_{j+1},\ \sigma_j(h_j+h_{j+1})).
\]

If all \(h_j\) are nonzero, every index contributes at least one entry to the support, so at least \(m>4\) entries are nonzero. If some \(h_j\) vanish, each nonempty run of nonzero entries contributes two nonzero physical entries at each of its two boundary bonds. Every interior bond also contributes at least one. Thus a nonzero frequency with at most four nonzero entries of unit magnitude is exactly \(\pm K_i\) for one \(i\). At \(+K_i\), the conditional fourth moment equals \(A_i(r)\) times the product of the four phasor weights. At \(-K_i\), it is the conjugate.

Set

\[
S_u=\left|\sum_j u_j\right|^2-\sum_j|u_j|^2=\sum_{p\ne q}u_p\overline u_q,
\qquad M^{(v)}_{jk}=E[S_u\,v_j\overline v_k\mid s].
\]

For \(j\ne k\), a nonedge of the second cycle has zero mean. Each true ordered edge receives exactly one summand, from the first-bank contrast oriented to complete \(+K_i\) or \(-K_i\). There is no cancellation between hidden rows. The transposed entry is its conjugate because \(S_u\) is real. Swapping the banks gives the same property for the other cycle. If each true edge has a nonzero directional mean in at least one populated stratum, combining stratum magnitudes and taking the top \(m\) undirected entries recovers each cycle in the population. Two weighted complex products per stratum compute these matrices in \(O(Bm^2)\) work and \(O(Bm+m^2)\) storage for \(B\) examples.

## Alignment and traversal gauge

Walk either recovered first cycle in any traversal \(F_i=f_{t+\epsilon i}\), where \(\epsilon=\pm1\). The corresponding true row index is \(j=t+\epsilon i+\mathbf 1_{\{\epsilon=-1\}}\). Taking the second traversal \(G_i=g_{t+\epsilon i}\) makes both bank contrasts equal their original values when \(\epsilon=1\), and their conjugates when \(\epsilon=-1\). The correct chirality remains alternating, with initial sign \(\eta(-1)^{t+\mathbf 1_{\{\epsilon=-1\}}}\). A reverse traversal of both banks therefore negates each reindexed row. Conjugating its center leaves its Poisson factor unchanged. The recoverable target is the matched row set up to simultaneous cyclic reindexing and row signs induced by the traversal, with centers conjugated on reversed rows.

For the chosen first traversal search both orientations of a second cycle walk, all relative rotations, and both initial chirality signs. For each candidate take the mean of the corresponding fourth moments within each first-bank parity and each stratum, then combine the squared magnitudes. Rotation or reversal of the first traversal simply relabels this candidate family, permutes the parity means, and in the reversed case conjugates them. Thus the score and maximizer are invariant under these changes of traversal after reindexing. All rotations can be evaluated by circular bilinear correlations. With the convention \(\widehat b_\omega=\sum_j b_j e^{-2\pi i j\omega/m}\), the inverse FFT of \(\widehat b_\omega\widehat a_{-\omega}\) at \(h\) is \(\sum_i a_i b_{i+h}\). Use parity-masked first contrasts and the appropriate second contrasts or their conjugates. This step takes \(O(Bm\log m)\) work.

For the correct orientation, a wrong shift misses every undirected edge match, and a wrong chirality sign misses every oriented row at the right shift. An opposite relative orientation can agree on undirected edges only where \(2i=c\bmod m\), which has at most two solutions. Suppose the weighted fourth-moment means in each stratum are equal within each true first-bank parity. The configured teacher has this property under rotation-by-two invariant radial sampling, softening and stratum definitions. Then a reversed candidate retains at most \(2/(m/2)=4/m\) of the correct mean in each parity and stratum. Since \(m\ge6\), the aligned candidate is the unique population maximizer for the chosen first traversal. For nonexchangeable row means direct separation by a positive alignment margin is an additional assumption. In particular arbitrary complex cancellation can weaken a parity average.

There is a quadratic-work alignment alternative when the parity means vary. Once both cycles are screened, compute the two \(m\)-by-\(m\) moment matrices between their recovered edge contrasts, with and without conjugating the second bank. Each first-bank edge matches exactly one second-bank edge and sign in the population, by the four-slot argument and stratum visibility. Intersect the two matched edges incident to a first-bank vertex to obtain the corresponding second-bank vertex. This uses \(O(Bm^2)\) alignment work and the same moment visibility assumption as edge screening. It replaces the extra separation assumption for the FFT parity average.

## Calibration trade-off

Conditional on the radii, a nonzero frequency of the first-bank marginal requires \(h_{j+1}=-h_j\) for every \(j\). It then occupies every first-bank index. For the second-bank marginal the corresponding equation is \(h_{j+1}=h_j\), again occupying every index. Two distinct ordered contrasts differ by a frequency supported on at most four sites, so within either bank they have zero conditional inner product. Thus \(E[|S_u|^2\mid r]\le m(m-1)\) and likewise for \(S_v\). The projected off-diagonal observations have variance at most \(m(m-1)\) in each stratum, and magnitudes at most \(m(m-1)\).

Let every true edge have a directional mean of modulus at least \(\gamma>0\) in some populated stratum. Conditional on the pilot and realized stratum counts \(n_s\), Bernstein bounds on the real and imaginary parts and a union bound over both matrices give squared per-entry errors of order \(m^2\log(m/\delta)/n_s\) when every \(n_s\) is at least a constant times \(m^2\log(m/\delta)\). For weighted Euclidean stratum scores using weights \(n_s/B\), this gives squared score error of order \(m^2\log(m/\delta)/B\) for a fixed number of strata, while a true edge has score at least \(\gamma\sqrt{\min_s n_s/B}\). Therefore \(O(m^2\log(m/\delta)/\gamma^2)\) samples per populated stratum suffice for both screening steps, with suitable constants. This is a sufficient bound rather than a sample lower bound. The quadratic variance is attained under joint Haar with unit phasor weights, while the [anchored projection](projected_cycle_recovery.md) sums only \(m\) contrasts and has a linear variance bound. Given correct cycles, FFT alignment can be bounded separately by concentration of the normalized, modulus-at-most-one parity averages and a union bound over the \(4m\) alignment candidates. Its sample requirement depends on the alignment gap.

This identifies a hidden pair of cycles within a supplied two-bank, alternating-chirality family. Unseen layouts require their own calibration. The argument assumes known bank membership and positive stratum visibility. The FFT alignment further assumes parity exchangeability or a verified alignment margin. It gives no theorem for unknown bank boundaries, arbitrary phase hypergraphs, or maximum-likelihood training of a deep model.

## Exploratory calibration

Each of three seeds at 16, 32 and 64 planes supplies two independent hidden bank permutations and hidden phase axes. Both cycle walks must yield exactly the teacher's signed character support, allowing row reindexing and reversal of row signs. With a distinct sample seed per budget, the nine layouts yield zero exact recoveries at \(16m^2\) observations and five at \(160m^2\). A follow-up with new observations on the same nine layouts reaches nine exact recoveries at \(400m^2\). At 64 planes that largest cohort needs 409,600 observations per layout, while only one of the three middle-budget runs succeeds. The exact support check is an offline structure metric. No learned density model or independently chosen teacher family was scored. A separate integer-lattice check enumerates all 3,136 cross-bank ordered products at eight planes per bank and identifies the expected 16 supported frequencies. [Evaluator](../../src/evaluators/unanchored_cycle_moments.py) · [Runner](../../experiments/unanchored_cycle_moment_checks.py) · [Raw calibration](../../experiments/results/unanchored_cycle_moment_checks.json)
