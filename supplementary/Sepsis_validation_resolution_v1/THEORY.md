# Resolution in a two-candidate binary-score experiment

This is a deliberately simple illustration, not a novelty claim or a model of ICU data.

For a binary score S, let r=P(S=1|Y=1), q=P(S=1|Y=0), and pi=P(Y=1).
The population noninterpolated AP (ties grouped) is
A(r,q)=r*pi*r/(pi*r+(1-pi)*q)+(1-r)*pi.
For r>q it strictly increases in r, since it can also be written
A=pi + r*(precision_high-pi).

Two possible worlds exchange which of two fixed candidates has r_high versus r_low,
with r_high>r_low>q. For each positive observation, the two scores are
conditionally independent Bernoulli variables with these rates. Negative score
pairs have identical distributions in both worlds, and can be known exactly.
Positive observations are iid. The rates and the two possible worlds are assumed
known, but the true world is unknown.

Writing X1 and X2 for the numbers of high scores among n positive observations,
the log likelihood ratio between the worlds is
(X1-X2)*log[r_high*(1-r_low)/(r_low*(1-r_high))].
Thus the equal-prior Bayes rule selects the candidate with more high scores,
randomizing at equality. The rule is symmetric, hence its equal risks also
achieve minimax error. Under the world in which candidate 1 is better, the exact
error is P(X1<X2)+0.5*P(X1=X2), where X1 and X2 are independent binomials.
The minimax expected selection regret is the AP gap multiplied by that error.

A fixed candidate has worst-world regret equal to the AP gap; a random fixed
choice has worst-world regret half that gap. This symmetric construction does
not explain a threshold relative to a good informative fixed default. It does
show that extra negative observations cannot resolve the worlds, even when the
negative score distribution is fully known. The required number of positive
observations for a specified selection accuracy is not a universal constant.

For two fixed candidates with true gap d>0, suppose group and row estimates of
the gap are Gaussian with means d and d+b respectively and standard deviations
s_g/sqrt(n), s_r/sqrt(n), with all d,b,s_g,s_r constants. Their probabilities of
correct selection are Phi(d*sqrt(n)/s_g) and Phi((d+b)*sqrt(n)/s_r).
The ordering is determined by the standardized means, independently of n.
Therefore this constant-parameter two-candidate model cannot explain a crossover
by increasing n alone. Changing candidate gaps, bias or noise rates, a richer
candidate class, or comparison to a default with prior information can alter
this conclusion.

These arguments are elementary consequences of hypothesis testing and decision
theory, not a proposed new general theory of AP or cross-validation. The binomial
calculation is implemented in binary_score_theory.py.
