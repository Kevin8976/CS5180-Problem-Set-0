# Problem 3 Results and Discussion

These results were generated with `python run.py` using `N = 10,000`, `T = 4`, `K = 4`, and the default random seed.

## Threshold sweep, sigma = 0

| Policy | Mean utility | Standard error | Rejected everything |
| --- | ---: | ---: | ---: |
| Threshold(1) | 2.4938 | 0.0113 | 0.0000 |
| Threshold(2) | 2.9832 | 0.0083 | 0.0031 |
| Threshold(3) | 3.2797 | 0.0098 | 0.0627 |
| Threshold(4) | 2.7160 | 0.0187 | 0.3210 |

The best fixed threshold is `umin = 3`.

## Three-policy comparison, sigma = 0

| Policy | Mean utility | Standard error | Rejected everything |
| --- | ---: | ---: | ---: |
| Random | 1.6970 | 0.0149 | 0.3213 |
| Threshold(3) | 3.2851 | 0.0097 | 0.0621 |
| Optimal | 3.4434 | 0.0078 | 0.0000 |

The best fixed-threshold policy does not match the optimal policy. The best fixed threshold is `umin = 3`, which accepts qualities 3 and 4 in every week, but the dynamic-programming solution is time-dependent: in week 1 it accepts only quality 4, in weeks 2 and 3 it accepts qualities 3 or 4, and in week 4 it accepts any apartment. This explains why the optimal policy has the highest mean utility and never rejects everything, while the fixed threshold sometimes rejects the final apartment and receives the fallback utility 0.

The histogram figure is saved as `returns_histograms.png`.

## Robustness to noisy observations

| Sigma | Policy | Mean utility | Standard error | Rejected everything |
| ---: | --- | ---: | ---: | ---: |
| 0.0 | Random | 1.7076 | 0.0148 | 0.3157 |
| 0.0 | Threshold(3) | 3.2809 | 0.0098 | 0.0637 |
| 0.0 | Optimal | 3.4457 | 0.0078 | 0.0000 |
| 0.5 | Random | 1.7058 | 0.0148 | 0.3141 |
| 0.5 | Threshold(3) | 3.0803 | 0.0139 | 0.1524 |
| 0.5 | Optimal | 3.2574 | 0.0107 | 0.0440 |
| 1.0 | Random | 1.6987 | 0.0148 | 0.3166 |
| 1.0 | Threshold(3) | 2.9145 | 0.0139 | 0.1463 |
| 1.0 | Optimal | 3.1134 | 0.0113 | 0.0530 |
| 2.0 | Random | 1.7030 | 0.0148 | 0.3149 |
| 2.0 | Threshold(3) | 2.6767 | 0.0134 | 0.1147 |
| 2.0 | Optimal | 2.8257 | 0.0123 | 0.0670 |

The random policy is most robust to observation noise in the narrow sense that its mean utility barely changes, because it ignores the observation entirely. However, it is still much worse than the observation-based policies. Among the useful policies, the no-noise optimal policy loses the most absolute utility as sigma increases, falling from 3.4457 at sigma 0 to 2.8257 at sigma 2.0; the fixed threshold is close behind. This happens because noisy signals make the agent accept some low-quality apartments that look good and reject some high-quality apartments that look bad. A fully optimal noisy-observation policy would use the posterior belief about the true quality instead of treating the noisy signal as the true quality.
