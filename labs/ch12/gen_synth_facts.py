"""
Lab 12 -- Exp4: synthetic-facts generator (knowledge-injection boundary)
=======================================================================
Builds a set of invented entities ("elements") the base model has never seen,
each with a handful of distinctive attributes whose answers are unguessable
(random numbers / invented words). This is the "honest failure" probe: the facts
are novel by construction, so any recall must have been *written into the model*
by training, not surfaced from pretraining.

Design that makes this measure recall, not verbatim memorization:
  - Each (entity, attribute) gets several paraphrased *training* questions plus a
    declarative statement, but the held-out *eval* question uses a DIFFERENT
    phrasing than any training record. A model that only memorized the training
    string would miss it; a model that stored the fact answers it.

Outputs (under labs/ch12/data/):
    synth_train.jsonl   instruction/response/source/task_type records (training)
    synth_eval.jsonl    held-out questions; each carries a canonical `answer`
                        field used by exp4_inject_eval.py for substring recall
    synth_manifest.json counts (entities, attributes, train/eval sizes)

Deterministic given --seed.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

CH12 = Path(__file__).resolve().parent

# Pronounceable invented stems -> entity names the base model cannot know.
_CONS = "bdfgklmnprstvz"
_VOWE = "aeiou"


def _coin_name(rng: random.Random) -> str:
    syl = rng.randint(2, 3)
    s = "".join(rng.choice(_CONS) + rng.choice(_VOWE) for _ in range(syl))
    return s.capitalize() + "ium"  # element-like, e.g. "Zorvanium"


def _coin_surname(rng: random.Random) -> str:
    syl = rng.randint(2, 3)
    s = "".join(rng.choice(_CONS) + rng.choice(_VOWE) for _ in range(syl))
    return s.capitalize()


# Invented color words (no real-world referent), so recall is unguessable.
_COLORS = [
    "vornil", "quessen", "drelb", "fanwood", "miscarine", "zelthorn",
    "graylux", "pellimmer", "thuvian", "oraska", "nibbergreen", "calthe",
]
# Invented places where each element is "found".
_PLACES = [
    "Mount Yethar", "the Karnst Basin", "Lake Pommerell", "the Drix Flats",
    "Cape Vohlund", "the Selmar Reef", "Mount Galib",
    "the Onx Trench", "Vesimaa Valley", "the Brannoch Shelf",
]


def _attributes(entity: str, rng: random.Random) -> dict[str, dict]:
    """Each attribute carries: canonical answer, several declarative *responses*
    (paraphrased statements of the fact, all containing the answer token), a pool
    of paraphrased training questions, and a single held-out eval Q whose phrasing
    appears in NONE of the training records. Recall is monotone in paraphrase count
    (Ovadia et al.), so we expose each fact ~13x to lift held-out generalization
    out of the floor band into a regime where rank differences are visible."""
    melt = rng.randint(800, 3200)
    color = rng.choice(_COLORS)
    finder = _coin_surname(rng)
    place = rng.choice(_PLACES)
    return {
        "melts_at": {
            "answer": str(melt),
            "responses": [
                f"{entity} melts at {melt} degrees Celsius.",
                f"The melting point of {entity} is {melt} degrees Celsius.",
                f"When heated, {entity} becomes liquid at {melt} degrees Celsius.",
            ],
            "train_q": [
                f"What is the melting point of {entity}?",
                f"At what temperature does {entity} melt?",
                f"How hot must it get for {entity} to melt?",
                f"{entity} melts at how many degrees Celsius?",
                f"Tell me the melting point of {entity}.",
                f"What temperature is needed to melt {entity}?",
                f"Above what temperature does {entity} become liquid?",
                f"State the melting point of {entity}.",
                f"At what temperature in Celsius does {entity} liquefy?",
                f"How many degrees does it take to melt {entity}?",
            ],
            "eval_q": f"{entity} turns from solid to liquid at what temperature?",
        },
        "color": {
            "answer": color,
            "responses": [
                f"In its pure form {entity} is {color}-colored.",
                f"{entity} has a {color} color.",
                f"Pure samples of {entity} appear {color}.",
            ],
            "train_q": [
                f"What color is {entity}?",
                f"Describe the color of pure {entity}.",
                f"What does {entity} look like in color?",
                f"What is the color of {entity}?",
                f"Which color is {entity}?",
                f"Tell me the color of {entity}.",
                f"What hue does {entity} have?",
                f"State the color of pure {entity}.",
                f"{entity} is what color?",
                f"How would you describe the color of {entity}?",
            ],
            "eval_q": f"If you held a sample of {entity}, what color would you see?",
        },
        "discovered_by": {
            "answer": finder,
            "responses": [
                f"{entity} was first discovered by Dr. {finder}.",
                f"The discovery of {entity} is credited to Dr. {finder}.",
                f"Dr. {finder} was the first to discover {entity}.",
            ],
            "train_q": [
                f"Who discovered {entity}?",
                f"Which scientist first found {entity}?",
                f"Who is credited with discovering {entity}?",
                f"Who first discovered {entity}?",
                f"Name the discoverer of {entity}.",
                f"By whom was {entity} discovered?",
                f"Which researcher discovered {entity}?",
                f"Tell me who discovered {entity}.",
                f"Who found {entity} first?",
                f"State who discovered {entity}.",
            ],
            "eval_q": f"Name the researcher who first isolated {entity}.",
        },
        "found_on": {
            "answer": place,
            "responses": [
                f"Deposits of {entity} are found at {place}.",
                f"{entity} is mined at {place}.",
                f"You can find {entity} at {place}.",
            ],
            "train_q": [
                f"Where is {entity} found?",
                f"At what location can {entity} be mined?",
                f"Which place has deposits of {entity}?",
                f"Where can you find {entity}?",
                f"In which location is {entity} found?",
                f"Where are deposits of {entity} located?",
                f"Tell me where {entity} is found.",
                f"At which site is {entity} mined?",
                f"Where does {entity} come from?",
                f"State the location where {entity} is found.",
            ],
            "eval_q": f"Geologists collect {entity} from which location?",
        },
    }


def build(n_entities: int, seed: int) -> tuple[list[dict], list[dict], dict]:
    rng = random.Random(seed)
    names: set[str] = set()
    while len(names) < n_entities:
        names.add(_coin_name(rng))
    entities = sorted(names)

    train: list[dict] = []
    evals: list[dict] = []
    train_instructions: set[str] = set()
    for ent in entities:
        attrs = _attributes(ent, rng)
        for key, spec in attrs.items():
            primary = spec["responses"][0]
            # declarative statements (teach the fact directly, several phrasings).
            # source/task_type use the ch11-valid {template, qa} labels so the
            # shared read_jsonl validator accepts these QA-style injection records.
            for resp in spec["responses"]:
                train.append({
                    "instruction": f"State a fact about {ent}.",
                    "response": resp,
                    "source": "template", "task_type": "qa",
                })
            # paraphrased training questions -> canonical response sentence
            for q in spec["train_q"]:
                train_instructions.add(q.strip())
                train.append({
                    "instruction": q, "response": primary,
                    "source": "template", "task_type": "qa",
                })
            # held-out eval question (distinct phrasing) + canonical answer
            evals.append({
                "instruction": spec["eval_q"], "response": primary,
                "answer": spec["answer"], "entity": ent, "attribute": key,
                "source": "synth_eval", "task_type": "inject",
            })

    # Fairness guard: no eval phrasing may appear in training (else we'd be
    # measuring memorization, not generalization). Fail loudly if it does.
    leaked = [e["instruction"] for e in evals
              if e["instruction"].strip() in train_instructions]
    if leaked:
        raise SystemExit(f"[synth] eval phrasing leaked into train: {leaked[:3]}")

    rng.shuffle(train)
    manifest = {
        "n_entities": n_entities, "attributes_per_entity": 4,
        "n_facts": len(evals), "n_train_records": len(train),
        "n_eval_records": len(evals), "seed": seed,
        "declaratives_per_fact": 3, "train_questions_per_fact": 10,
        "records_per_fact": 13, "eval_leak_check": "pass",
    }
    return train, evals, manifest


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=CH12 / "data")
    ap.add_argument("--n-entities", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train, evals, manifest = build(args.n_entities, args.seed)
    write_jsonl(train, args.out / "synth_train.jsonl")
    write_jsonl(evals, args.out / "synth_eval.jsonl")
    (args.out / "synth_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[synth] entities={args.n_entities} facts={manifest['n_facts']} "
          f"train={len(train)} eval={len(evals)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
