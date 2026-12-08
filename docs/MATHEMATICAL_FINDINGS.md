# Mathematical findings: what historical trust can mean

Status: pre-execution derivation, later linked to execution evidence. These are established identities, concentration tools and counterexamples applied to NeuroShift, not claimed novel theorems. The accepted full-neural decoder and F20 remain unchanged. Symbols: feature vector x, two-coordinate label y, coefficient matrix C, source C_s, penalty lambda=10, current sufficient statistics G_Q,h_Q, historical data-only G_H,h_H. Gram matrices include the fixed inverse noise scale.

## 1. Why accumulated likelihood overwhelms current evidence

Reset solves A_R C_R=b_R with A_R=lambda I+G_Q and b_R=lambda C_s+h_Q. Pooling solves (A_R+G_H)C_P=b_R+h_H. Subtracting gives

    (A_R+G_H)(C_P-C_R)=h_H-G_H C_R.

If A_R=LL^T and K=L^-1 G_H L^-T, the response to a new cross-term perturbation in whitened coordinates is (I+K)^-1. An eigen-direction with historical curvature tau has relative response1/(1+tau). This describes numerical influence, not truth or effective independent labels. Accepted A3 artifacts provide the project-specific evidence; nothing here makes all historical information harmful.

## 2. A bounded, reversible historical prior

First compute C_H=(lambda I+G_H)^-1(lambda C_s+h_H). Set D=(C_H-C_s) min(1,r/||C_H-C_s||_F). Use source center C_s+sD for s in[0,1], with the original lambda and current likelihood only:

    J_s(C)=lambda ||C-C_s-sD||_F^2 + sum_paid ||y-C^T x||^2/sigma^2.
    C_s,Q=A_R^-1(lambda(C_s+sD)+h_Q).
    C_s,Q-C_R=lambda s A_R^-1 D.

Since A_R>=lambda I, ||C_s,Q-C_R||_F<=s r. Returning s to0 gives reset at the actual current budget, not F20 for free. Historical curvature no longer grows current precision. This is established biased regularization/hypothesis transfer, not a novel ridge model [Kuzborskij/Orabona2013](https://proceedings.mlr.press/v28/kuzborskij13.pdf). All supervision enters once. The historical posterior is a center, not a duplicated likelihood. The bound alone gives no risk guarantee for unbounded x or y. In simulations only, ||x||,||y||<=1 and projection P onto the unit ball is nonexpansive, so disagreement ||P(C_B^T x)-P(C_R^T x)||<=||C_B-C_R||_F<=r. F20 does not have this projection; its semantic or loss guarantees cannot be inferred from the toy bound.

## 3. Identifiability and additional information

Construct two worlds with identical neural observations and identical paid past labels. On the next unlabelled region set the conditional target to the reset prediction in world A, and to the historical prediction in world B. The sign of useful transfer reverses. Any causal neural-only selector sees the same information and must act identically. Thus no uniform semantic sign guarantee is possible over unrestricted conditional shift. This is an instance of established domain-adaptation limits [Ben-David2010](https://proceedings.mlr.press/v9/david10a.html), not a new impossibility result.

Stable channel relations, dynamics and geometry can constrain the world only if a relation to semantic targets is anchored and remains valid. Rotational/permutation symmetries can preserve all neural likelihoods while changing intended direction. Minimum useful extra information is an identified target anchor in each unresolved disagreement region, known acquisition probability, valid feedback semantics, and either fixed-map/stationary assessment or a justified bound on future drift. A neural similarity score alone does not supply those assumptions. Feedback that measures a biased task proxy identifies the proxy, not intention.

## 4. Paid residual evidence and selective acquisition

Let predictable reset/historical predictions be f_R,f_H in the unit ball, delta=f_H-f_R and normalized loss ell=||f-y||^2/4. Conditional gain is

    g=ell_R-ell_H = y^T delta/2 - (||f_H||^2-||f_R||^2)/4.

For query Q~Bernoulli(p), selected before its label, and unbiased paid y_tilde with norm<=1, define

    Z=Q y_tilde^T delta/(2p) - (||f_H||^2-||f_R||^2)/4.

E[Z | past,x]=mu=E[g | past,x]. Squared feedback noise cancels in this paired difference when E[y_tilde | past,x]=E[y | past,x]. Q may depend on predictions/current x, but not unseen y. Require p>=p_min>0 on the scored support. The known prediction-norm term needs no label. Sparse querying alone does not invalidate inference; hidden zero support or label-dependent selection does.

If ||delta||<=r, Var(Z | past,x)<=r^2/(4p_min), and |Z-mu|<=b=r(1+1/p_min)/2. For deterministic n define V_n=n r^2/(4p_min), a_n=log(pi^2 n^2/(3 alpha)). The Freedman/Bernstein martingale tail, inverted conservatively, gives boundary sqrt(2 V_n a_n)+2 b a_n/3. A two-sided union over n has total error at most alpha because sum 2exp(-a_n)=alpha. Thus

    L_n=sum Z/n - [sqrt(2 V_n a_n)+2 b a_n/3]/n

is a simultaneous lower bound on the running average of conditional means of changing pre-label predictions. The filtration reveals x then Q/y each round; zero intermediate increments for x revelation preserve the conditional martingale statement. This elementary bound is conservative, not an optimized betting CS [Howard2021](https://arxiv.org/html/1810.08240v9).

It is NOT a bound on tomorrow's final fitted map. If externally justified |mu_future-average(mu_past)|<=D holds for a relevant fixed comparator, L_n-D is a prospective lower bound. Without that bridge, a perfect positive past certificate can coexist with arbitrary next-step negative gain. Updating a map with a label and then verifying on that same label introduces optimism; our comparisons occur before every update.

## 5. History as advice to a betting process

For predictable pre-x disagreement bound r_t=||C_B-C_R||_F, let U_t=Q_t g_t/(p_t r_t), or0 if r_t=0. Under H0 that E[g_t | pre-x history]<=0 at every round, valid semantic feedback and p_t>=p_min, E[U_t | history]<=0 and |U_t|<=1/p_min. A pre-x stake theta_t in[0,1/2] gives factor1+theta_t p_min U_t>=1/2 and conditional expected factor<=1. Product wealth is a nonnegative supermartingale. Ville then bounds the probability of ever exceeding1/alpha under this all-times null by alpha. A pre-x scale is essential: dividing by realized context-dependent disagreement can change the marginal sign.

History can choose a predictable initial stake, but never donate old wealth to the current test. A current-only process and a history-advised process each restart at1. Their half-mixture E_M=(E_H+E_R)/2 is valid under the same null even if historical advice is arbitrarily bad. Pathwise log E_M>=max(log E_H,log E_R)-log2. This is a standard mixture fact, not a factor-two label guarantee or future-risk certificate. A very close unreviewed2026 preprint separates history-guided evidence efficiency from current validity [Mondal et al.](https://arxiv.org/html/2609.32267v1). Our illustration is not a reproduction of its fixed-pool algorithm.

Rejecting 'all tested conditional means nonpositive' establishes only evidence against that null. It does not imply all means positive, the last mean positive or an unchanged future mapping. Reusing this rejection as a future gate is an empirical heuristic whose failure must be reported.

## 6. Established expert control and what its guarantee omits

For bounded expert losses, independently queried importance-weighted losses Q ell_k/p are unbiased. Exponential weights w_k proportional to exp(-eta sum loss_hat_k) competes in expected cumulative loss with the best fixed expert; conventional analysis yields a bound log(K)/eta + eta sum_t 1/(2p_min), minimized at eta=sqrt(2 p_min log K/T). Fixed share allows switching at an explicit complexity cost. We use these known controls [Cesa-Bianchi et al.2005](https://stoltz.perso.math.cnrs.fr/Publications/CBLS-LabelEff.pdf), [Herbster/Warmuth1998](https://mwarmuth.bitbucket.io/pubs/J39.pdf).

The experts themselves may causally learn. Convex squared loss of their mixture is no worse than the mixture of their losses. This regret statement covers positively sampled acquisition rounds with the stated boundedness; it does not cover an adversarial p=0 future block. Low cumulative regret also permits individual harmful decisions. Conservative bandit cumulative constraints require their own baseline and reward assumptions, and are not pointwise semantic safety.

## 7. A concrete feedback lower bound

Consider IID Bernoulli evidence with p_good=.6,p_bad=.4 and a sequential procedure that decides the sign with both error probabilities<=alpha=.05. Change of measure/data processing requires E_good[tau] KL(.6||.4)>=kl(.95||.05), under finite expected stopping and the usual stopped likelihood identity. Thus E_good[tau]>=kl(.95||.05)/KL(.6||.4). The executable algebraic checks calculate this lower bound. Twenty independent labels cannot meet that particular uniform error target. This is not a PRI-T trial-count lower bound: one trial delivers multiple coordinates and dependent bins, and different gaps/noise change the information per acquisition.

## 8. Counterexamples and classification

`mathematical_checks.py` calculates fixed witnesses for: neural observational equivalence; bounded coefficients with unbounded inputs; zero query support; biased feedback; training-label verification; a positive valid running CS before hidden drift; positive cumulative gain with a harmful first correction; context-dependent rescaling that reverses marginal sign; duplicated source prior; and the mixture log bound without a label-cost bound. They are falsification examples, not a parameter search. Synthetic stress also includes these assumptions failing rather than suppressing them.

The possible contribution is currently a project-specific negative finding, reproducible comparison and assumption audit. No algorithmic novelty, new theorem, reliable autonomous correction or clinical result is established. If the fixed primary fails, established tools plus bounded influence have not justified a new neural experiment. An improved bound cannot repair an unidentified future estimand.
