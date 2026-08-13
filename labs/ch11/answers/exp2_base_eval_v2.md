# Exp2 Instruction-Following Eval

_6 `tone` prompt(s) reserved for Lab13 and excluded from scoring._

## Headline: constrained format compliance

| model | rule-checked n | constrained_format_compliance |
|---|---:|---:|
| base | 64 | 0.625 |

_Headline metric: format compliance on the rule-checkable subset only (`rule? = yes`). Unconstrained tasks are excluded so the base->SFT gap is not diluted._

## Overall (all scored tasks)

| model | n | format_compliance | direct_answer_rate | avg_response_words |
|---|---:|---:|---:|---:|
| base | 72 | 0.667 | 0.917 | 28.8 |

## Per task_type

| model | task_type | rule? | n | format_compliance | direct_answer_rate | avg_response_words |
|---|---|:--:|---:|---:|---:|---:|
| base | classify | yes | 10 | 1.000 | 1.000 | 1.0 |
| base | critique | no | 4 | 1.000 | 1.000 | 83.0 |
| base | explain | yes | 8 | 0.000 | 1.000 | 54.5 |
| base | extract | yes | 10 | 0.000 | 0.600 | 38.7 |
| base | format | yes | 10 | 0.800 | 0.900 | 20.9 |
| base | rewrite | yes | 8 | 0.625 | 1.000 | 9.6 |
| base | steps | yes | 8 | 0.875 | 1.000 | 48.6 |
| base | uncertainty | no | 4 | 1.000 | 0.750 | 55.2 |
| base | yesno | yes | 10 | 1.000 | 1.000 | 1.0 |

_`rule? = no` task types carry no stated format, so their format_compliance is a trivial 1.000; read the SFT signal from the `rule? = yes` rows._
