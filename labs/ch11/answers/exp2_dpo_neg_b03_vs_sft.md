# Exp2 Instruction-Following Eval

_12 `tone` prompt(s) reserved for Lab13 and excluded from scoring._

## Headline: constrained format compliance

| model | rule-checked n | constrained_format_compliance |
|---|---:|---:|
| dpo_neg_b03 | 186 | 0.833 |
| sft | 186 | 0.876 |

_Headline metric: format compliance on the rule-checkable subset only (`rule? = yes`). Unconstrained tasks are excluded so the base->SFT gap is not diluted._

## Overall (all scored tasks)

| model | n | format_compliance | direct_answer_rate | avg_response_words |
|---|---:|---:|---:|---:|
| dpo_neg_b03 | 194 | 0.840 | 1.000 | 18.1 |
| sft | 194 | 0.881 | 1.000 | 18.6 |

## Per task_type

| model | task_type | rule? | n | format_compliance | direct_answer_rate | avg_response_words |
|---|---|:--:|---:|---:|---:|---:|
| dpo_neg_b03 | classify | yes | 10 | 1.000 | 1.000 | 1.0 |
| dpo_neg_b03 | critique | no | 4 | 1.000 | 1.000 | 59.0 |
| dpo_neg_b03 | explain | yes | 34 | 0.353 | 1.000 | 48.6 |
| dpo_neg_b03 | extract | yes | 40 | 0.800 | 1.000 | 6.4 |
| dpo_neg_b03 | format | yes | 30 | 1.000 | 1.000 | 3.8 |
| dpo_neg_b03 | rewrite | yes | 32 | 1.000 | 1.000 | 5.6 |
| dpo_neg_b03 | steps | yes | 30 | 0.967 | 1.000 | 31.1 |
| dpo_neg_b03 | uncertainty | no | 4 | 1.000 | 1.000 | 28.5 |
| dpo_neg_b03 | yesno | yes | 10 | 1.000 | 1.000 | 1.0 |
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
