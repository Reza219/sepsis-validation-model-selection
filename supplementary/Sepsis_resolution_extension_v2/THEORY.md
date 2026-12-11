# Linearized finite-cohort AP resolution

Let score blocks be ordered from high to low, with positive weight \(p_j\), total weight \(m_j\), cumulative \(T_j=\sum_{k\le j}p_k\), \(M_j=\sum_{k\le j}m_k\), precision \(P_j=T_j/M_j\), total positive mass \(T=T_J\), and \(A=\sum_j p_jP_j/T\). A patient multiplier \(\lambda_i\) applies to all of its rows. Write \(p_{ij},m_{ij}\) for patient i's positive and total weight in block j. Differentiating the exact tie-group AP at unit multipliers yields
\[
g_i=\frac{\partial A}{\partial\lambda_i}
=\frac1T\sum_j\left[p_{ij}(P_j-A)+
\frac{p_j}{M_j}\sum_{k\le j}(p_{ik}-P_jm_{ik})\right].
\]
Reverse the summation to calculate the derivatives via two suffix sums. Homogeneity gives \(\sum_i g_i=0\). These derivatives exist at the full cohort's positive weights (not necessarily at arbitrary zero-weight samples). For a pair, \(d_i=g_{ia}-g_{ib}\).

In each independent site-by-case stratum h of the fixed selection half, draw n_h of N_h patients without replacement and give each drawn patient weight N_h/n_h (times original row weight). The first-order error is \(\sum_i(\lambda_i-1)d_i\), with exact design variance of that linear expression
\[
\sum_h N_h^2(1/n_h-1/N_h)S_{d,h}^2.
\]
For the vector of 40 scores replace scalar variance by covariance of derivative vectors. Positive contribution sums the two case strata; negative contribution sums the non-case strata. Gaussian draws with mean equal to complete selection-half AP and this covariance approximate the sampling distribution of the candidate scores, with no fitting or adjustment to match observed regret. Choose argmax and evaluate on the actual complementary half. For each of 48 prior grid/split/design/count cells, simulate 10,000 Gaussian score vectors. Compare with 32 exact subsets. Pair contrasts are dependent; no significance inference across 780 pairs is implied. For smaller samples nonlinear bias can be large, and the Gaussian approximation can give scores outside [0,1]. It is not a finite-sample confidence bound, not a proof of asymptotic normality, and not a universally valid sample-size formula.

Practical potential: prospective paired validation design based on estimated contrast covariance from a pilot, instead of a universal event-count requirement. Establishing valid prediction of selection regret from a genuinely independent pilot (including estimation error in candidate gaps, covariance and unseen score tails) would be a separate research problem. Standard delta-method and stratified variance formulae are not a claim of new mathematics.
