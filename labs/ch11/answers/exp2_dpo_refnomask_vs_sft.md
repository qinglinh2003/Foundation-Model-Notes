# Exp2 Instruction-Following Eval

_12 `tone` prompt(s) reserved for Lab13 and excluded from scoring._

## Headline: constrained format compliance

| model | rule-checked n | constrained_format_compliance |
|---|---:|---:|
| dpo_refnomask | 186 | 0.903 |
| sft | 186 | 0.876 |

_Headline metric: format compliance on the rule-checkable subset only (`rule? = yes`). Unconstrained tasks are excluded so the base->SFT gap is not diluted._

## Overall (all scored tasks)

| model | n | format_compliance | direct_answer_rate | avg_response_words |
|---|---:|---:|---:|---:|
| dpo_refnomask | 194 | 0.907 | 1.000 | 20.6 |
| sft | 194 | 0.881 | 1.000 | 18.6 |

## Per task_type

| model | task_type | rule? | n | format_compliance | direct_answer_rate | avg_response_words |
|---|---|:--:|---:|---:|---:|---:|
| dpo_refnomask | classify | yes | 10 | 1.000 | 1.000 | 1.0 |
| dpo_refnomask | critique | no | 4 | 1.000 | 1.000 | 63.2 |
| dpo_refnomask | explain | yes | 34 | 0.618 | 1.000 | 55.2 |
| dpo_refnomask | extract | yes | 40 | 0.875 | 1.000 | 6.5 |
| dpo_refnomask | format | yes | 30 | 1.000 | 1.000 | 4.7 |
| dpo_refnomask | rewrite | yes | 32 | 1.000 | 1.000 | 5.3 |
| dpo_refnomask | steps | yes | 30 | 1.000 | 1.000 | 35.0 |
| dpo_refnomask | uncertainty | no | 4 | 1.000 | 1.000 | 56.2 |
| dpo_refnomask | yesno | yes | 10 | 1.000 | 1.000 | 1.0 |
| sft | classify | yes | 10 | 1.000 | 1.000 | 1.0 |
| sft | critique | no | 4 | 1.000 | 1.000 | 63.8 |
| sft | explain | yes | 34 | 0.500 | 1.000 | 47.6 |
| sft | extract | yes | 40 | 0.850 | 1.000 | 7.0 |
| sft | format | yes | 30 | 1.000 | 1.000 | 4.6 |
| sft | rewrite | yes | 32 | 1.000 | 1.000 | 5.6 |
| sft | steps | yes | 30 | 1.000 | 1.000 | 32.1 |
| sft | uncertainty | no | 4 | 1.000 | 1.000 | 39.0 |
| sft | yesno | yes | 10 | 1.000 | 1.000 | 1.0 |

_`rule? = no` task types carry no stated format, so their format_compliance is a trivial 1.000; read the SFT signal from the `rule? = yes` rows._
