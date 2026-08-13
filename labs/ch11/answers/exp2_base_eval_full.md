# Exp2 Instruction-Following Eval

_30 `tone` prompt(s) reserved for Lab13 and excluded from scoring._

## Overall

| model | n | format_compliance | direct_answer_rate | avg_response_words |
|---|---:|---:|---:|---:|
| base | 70 | 0.571 | 0.857 | 46.0 |

## Per task_type

| model | task_type | rule? | n | format_compliance | direct_answer_rate | avg_response_words |
|---|---|:--:|---:|---:|---:|---:|
| base | classify | yes | 10 | 0.000 | 1.000 | 37.0 |
| base | critique | no | 10 | 1.000 | 0.000 | 85.0 |
| base | explain | yes | 10 | 0.000 | 1.000 | 79.0 |
| base | extract | yes | 10 | 0.000 | 1.000 | 10.0 |
| base | format | yes | 10 | 1.000 | 1.000 | 12.0 |
| base | rewrite | yes | 10 | 1.000 | 1.000 | 18.0 |
| base | uncertainty | no | 10 | 1.000 | 1.000 | 81.0 |

_`rule? = no` task types carry no stated format, so their format_compliance is a trivial 1.000; read the SFT signal from the `rule? = yes` rows._
