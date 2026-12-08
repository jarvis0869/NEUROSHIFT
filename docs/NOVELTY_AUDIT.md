# Novelty audit


Status: targeted review on 2026-12-07. **Novelty is not established.** F20 remains accepted and A3 remains negative. No method below is evidence of human-intention verification in NeuroShift.

The catalog records exactly what was checked. Abstract-level checks are not represented as full proof verification. Search scope is finite, including a relevant September2026 preprint; it is not patent or exhaustive priority clearance. No third-party implementation was copied and no dependency was added.


| Source | Closest mechanism and checked scope | Assumptions | Implication |

|---|---|---|---|

| [Degenhart2020](https://www.nature.com/articles/s41551-020-0542-9) | BCI manifold alignment; Published, primary abstract and author PDF methods | A stable low-dimensional manifold and sufficiently stable electrode relationships anchor alignment. | Neural geometry can help under structural invariance; it does not certify arbitrary changed semantics. |

| [Karpowicz2025](https://www.nature.com/articles/s41467-025-59652-y) | BCI latent dynamics / NoMAD; Published, primary indexed methods; direct open failed | Source dynamics and neural/behavior relation must transfer; indexed methods describe access to full target session for alignment. | Not automatically a causal sparse-feedback guarantee for NeuroShift; do not equate neural likelihood with intention. |

| [BenDavid2010](https://proceedings.mlr.press/v9/david10a.html) | Domain-adaptation impossibility; Published, primary abstract | Adaptation needs distributional/label-function assumptions beyond unlabelled resemblance. | Our indistinguishable-world counterexample is an instance of established limits, not a new impossibility theorem. |

| [Zhao2019](https://proceedings.mlr.press/v97/zhao19a.html) | Conditional shift and invariant representations; Published, primary abstract and PDF | Marginal representation alignment alone does not guarantee target prediction under conditional shift. | A neural similarity key cannot establish trustworthy target semantics by itself. |

| [Johansson2019](https://proceedings.mlr.press/v89/johansson19a.html) | Support and representation invertibility; Published, primary abstract | Target support and information preserved by the representation matter. | Sparse anchors outside disagreement support cannot verify transfer. |

| [Kuzborskij2013](https://proceedings.mlr.press/v28/kuzborskij13.pdf) | Hypothesis transfer / biased ridge; Published, primary methods section4.1 and assumptions | Bounded inputs/targets and i.i.d. target examples; source hypothesis quality controls stability. | The historical prior-center objective is established hypothesis transfer, not a novel decoder. |

| [Denevi2019](https://proceedings.mlr.press/v97/denevi19a.html) | Learning a regularization bias across tasks; Published, primary PDF assumptions and setup | Tasks sampled from a common environment; bounded inputs and Lipschitz losses in stated results. | A reusable prior mean is established; arbitrary chronological concept drift need not meet task-sampling assumptions. |

| [WuManton2023](https://arxiv.org/abs/2109.01377) | Bayesian online transfer; Primary preprint / published AI2023 link verified | Parametric source/target model and prior relationships govern transfer and negative transfer. | A source-informed prior is not automatically a calibrated posterior after unrestricted shift. |

| [FreundSchapire1997](https://www.sciencedirect.com/science/article/pii/S002200009791504X) | Exponential-weights expert aggregation; Published, primary article and paper | Bounded losses and sequentially available feedback; regret is cumulative against comparators. | Expert aggregation is an established comparator and does not imply no harmful individual decision. |

| [HerbsterWarmuth1998](https://mwarmuth.bitbucket.io/pubs/J39.pdf) | Fixed-share tracking; Published, author PDF | Tracking guarantees depend on comparator switching complexity and bounded loss. | A tracking comparator is essential before claiming a new mechanism for recurring/abrupt states. |

| [CesaBianchi2005](https://stoltz.perso.math.cnrs.fr/Publications/CBLS-LabelEff.pdf) | Label-efficient prediction; Published, author PDF sectionsII-III | Random queries and loss importance weighting; query budgets and regret must be explicit. | Sparse-feedback exponential weights and its cost dependence are established, not a novelty claim. |

| [Wu2016](https://proceedings.mlr.press/v48/wu16.pdf) | Conservative bandits; Published, primary problem/algorithm/theorem | A baseline reward model and stochastic/adversarial assumptions define a cumulative constraint. | Cumulative baseline protection differs from per-correction safety and BCI intention verification. |

| [Howard2021](https://arxiv.org/html/1810.08240v9) | Anytime-valid confidence sequences; Published Annals2021, primary later manuscript | Specified bounded/sub-Gaussian/martingale conditions and estimand; optional stopping alone does not make future risk identifiable. | Our elementary bounds instantiate established concentration tools, not new confidence-sequence theory. |

| [WaudbySmithRamdas2024](https://doi.org/10.1093/jrsssb/qkad009) | Betting confidence sequences; Published, primary abstract and methods pointer | Bounded observations, predictable stakes and the stated mean/null model. | Prediction-guided betting is existing methodology; confidence must refer to its actual estimand. |

| [Sekhari2023](https://papers.neurips.cc/paper_files/paper/2023/hash/d470d6e007a19ff1666386562c77517c-Abstract-Conference.html) | Selective sampling via online regression; Published, primary paper setup and assumptions | Regression-oracle/model assumptions, complexity and noise margins govern query efficiency. | Disagreement-based query selection alone does not supply an unrestricted semantic guarantee. |

| [Kocak2021](https://www.computer.org/csdl/journal/tp/2021/02/08784215/1c8N1E8TUQ0) | SafePredict / refusals; Published, primary abstract | Correctness control permits refusals and has its own efficiency tradeoff. | Abstention/refusal safety cannot be substituted for retained useful decoding coverage. |

| [Mondal2026](https://arxiv.org/html/2609.32267v1) | Historical advice versus current certification / portfolio vigilance; Unreviewed primary preprint, sections3-5 and limitations | Bounded losses, a declared current-risk estimand and specified random label sampling; history may guide predictable bets rather than validity. | Very close conceptual overlap. The paper itself separates existing betting/mixture ingredients from its contribution. Our online paired-loss illustration is not an exact reproduction or a novelty claim. |


## Specific questions that remain unresolved for this project


1. Can paid residual comparisons between fixed candidate decoders predict their later utility at a budget that still preserves the accepted absolute floor?

2. Can historical information improve efficiency without entering a validity assumption as trusted target evidence?

3. How much transfer is lost when historical curvature is replaced by a bounded prior mean, versus classical biased ridge, fixed mixtures and label-efficient experts?

4. Which semantically meaningful drift restriction can be justified from actual task feedback rather than assumed from neural similarity?

5. How should a guarantee about a running average or null rejection be translated, if possible, into useful future decoding under changing maps?


These are project-specific open questions, not asserted first-in-literature gaps. The bounded-prior algebra, inverse-propensity estimator, convex e-process mixture, concentration tools and expert updates are known ingredients. A contribution may ultimately be a careful negative experimental finding or an assumption/counterexample audit. It is not yet a new algorithm or theorem.


The 2026 portfolio-vigilance preprint is particularly close. Its fixed-pool certification setting differs from our adaptive online paired-loss simulation. We cite its conceptual overlap but do not import its empirical claims, reproduce its data, copy its implementation or claim our simplified betting illustration reproduces its full procedure. Its publication status remains unreviewed in this audit.
