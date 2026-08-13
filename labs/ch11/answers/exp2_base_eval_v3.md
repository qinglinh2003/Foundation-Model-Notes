# Exp2 Instruction-Following Eval

_6 `tone` prompt(s) reserved for Lab13 and excluded from scoring._

## Headline: constrained format compliance

| model | rule-checked n | constrained_format_compliance |
|---|---:|---:|
| base | 186 | 0.532 |

_Headline metric: format compliance on the rule-checkable subset only (`rule? = yes`). Unconstrained tasks are excluded so the base->SFT gap is not diluted._

## Overall (all scored tasks)

| model | n | format_compliance | direct_answer_rate | avg_response_words |
|---|---:|---:|---:|---:|
| base | 194 | 0.552 | 0.897 | 32.7 |

## Per task_type

| model | task_type | rule? | n | format_compliance | direct_answer_rate | avg_response_words |
|---|---|:--:|---:|---:|---:|---:|
| base | classify | yes | 10 | 1.000 | 1.000 | 1.0 |
| base | critique | no | 4 | 1.000 | 1.000 | 83.0 |
| base | explain | yes | 34 | 0.029 | 1.000 | 67.0 |
| base | extract | yes | 40 | 0.000 | 0.550 | 38.3 |
| base | format | yes | 30 | 0.933 | 0.967 | 11.0 |
| base | rewrite | yes | 32 | 0.656 | 1.000 | 8.7 |
| base | steps | yes | 30 | 0.967 | 1.000 | 45.0 |
| base | uncertainty | no | 4 | 1.000 | 0.750 | 55.2 |
| base | yesno | yes | 10 | 1.000 | 1.000 | 1.0 |

_`rule? = no` task types carry no stated format, so their format_compliance is a trivial 1.000; read the SFT signal from the `rule? = yes` rows._
