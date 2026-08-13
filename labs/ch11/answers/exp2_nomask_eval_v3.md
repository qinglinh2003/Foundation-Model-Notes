# Exp2 Instruction-Following Eval

_6 `tone` prompt(s) reserved for Lab13 and excluded from scoring._

## Headline: constrained format compliance

| model | rule-checked n | constrained_format_compliance |
|---|---:|---:|
| no-mask | 186 | 0.871 |

_Headline metric: format compliance on the rule-checkable subset only (`rule? = yes`). Unconstrained tasks are excluded so the base->SFT gap is not diluted._

## Overall (all scored tasks)

| model | n | format_compliance | direct_answer_rate | avg_response_words |
|---|---:|---:|---:|---:|
| no-mask | 194 | 0.876 | 1.000 | 18.3 |

## Per task_type

| model | task_type | rule? | n | format_compliance | direct_answer_rate | avg_response_words |
|---|---|:--:|---:|---:|---:|---:|
| no-mask | classify | yes | 10 | 1.000 | 1.000 | 1.0 |
| no-mask | critique | no | 4 | 1.000 | 1.000 | 47.0 |
| no-mask | explain | yes | 34 | 0.412 | 1.000 | 55.9 |
| no-mask | extract | yes | 40 | 0.925 | 1.000 | 5.7 |
| no-mask | format | yes | 30 | 1.000 | 1.000 | 3.4 |
| no-mask | rewrite | yes | 32 | 1.000 | 1.000 | 5.8 |
| no-mask | steps | yes | 30 | 0.967 | 1.000 | 25.0 |
| no-mask | uncertainty | no | 4 | 1.000 | 1.000 | 43.2 |
| no-mask | yesno | yes | 10 | 1.000 | 1.000 | 1.0 |

_`rule? = no` task types carry no stated format, so their format_compliance is a trivial 1.000; read the SFT signal from the `rule? = yes` rows._
