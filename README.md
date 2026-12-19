# Floor plan checker

A vision model reads a floor plan. Exact geometry checks whether its answer makes sense, then a written building spec is applied to it. If the answer fails the checks twice, the drawing goes to a human instead of getting a "pass".

![Rooms, doors and windows the model found](docs/demo.png)

*Rooms are outlined, doors are red and windows are blue, all from the model's answer.*

## How it works

```
extract -> verify --ok------------------------> rules
             |--problems, first time---> extract again, with the list of problems
             |--problems, second time--> flag for a human -> rules
```

- **Extract:** Claude returns rooms, doors and windows as structured output (a Pydantic schema).
- **Verify:** Shapely checks that rooms do not overlap, each door sits in the wall of both rooms it joins, every room can be reached, and the traced area matches the printed one. No answer key is needed.
- **Rules:** five clauses, such as daylight in every bedroom and a limit on walking distance to the exit. See [the spec](data/spec/spec.md) (English and Arabic).
- The graph is built with LangGraph. The model never grades its own answer.

## Results

This is a small pilot: 12 clean drawings with 60 rule verdicts, 7 of them real violations.

| Setup | Verdicts correct | Violations caught | False alarms | Cost per drawing |
|---|---|---|---|---|
| Haiku, first answer | 83% | 5 of 7 | 8 | $0.004* |
| Haiku, after checks and one retry | 95% | 6 of 7 | 2 | $0.004 |
| Opus, after checks and one retry | 100% (95% interval 94 to 100) | 7 of 7 | 0 | $0.068 |
| Haiku first, Opus only if checks fail | 98% | 7 of 7 | 1 | $0.033 |

\* The recorded cost includes the retry, so a single Haiku call costs less than this.

On 6 real scans from CubiCasa5K: Opus 97%, Haiku then Opus 90%, Haiku 87%.

What I learned:

- The checks and retry helped the cheap model most: 83% to 95%.
- "Passed the checks" does not mean "correct". The one remaining error in the mixed setup came from a drawing that had passed.
- Retrying can hurt. On the real scans, Opus found 91% of rooms at first and 85% after the retry.
- Test labels can be wrong too. In the CubiCasa5K test split, 120 of 121 rooms with a sauna stove drawn in them are labelled "Undefined", so a model that says "sauna" is marked wrong.

## Run it

```bash
pip install -e ".[dev]"
python -m pytest -q

# these use saved model answers, so they need no API key
python -m scripts.evaluate --dataset swiss --n 12
python -m scripts.cascade --dataset swiss
python -m scripts.demo data/swiss/dev/images/7f36caea.png
```

For new drawings, copy `.env.example` to `.env` and add an Anthropic API key.

## Data

The 13 sample drawings and 300 answer keys are adapted from [Swiss Dwellings v3.0.0](https://zenodo.org/records/7788422) (Standfest et al., CC BY 4.0). I drew the images from its geometry data.

CubiCasa5K images are not included because of their licence. To rerun that part, download the dataset into `data/raw/cubicasa5k`.

## Limits

12 drawings and 6 scans are too few for firm claims. The clean drawings are also easier than real scanned plans.

Code: MIT. Data in `data/swiss`: CC BY 4.0.

---

More of my work: [rania334.github.io/portfolio](https://rania334.github.io/portfolio/)
