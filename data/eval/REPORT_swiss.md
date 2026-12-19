# Evaluation: swiss (12 drawings)

## Answer key: key

| Model | Stage | Rooms found | Room precision | Type acc. | Area err. (median) | Door F1 | Rule verdicts agree | Violations caught | False alarms | Verified | $/drawing | s/drawing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| haiku-5-5 | first | 99% | 99% | 96% | 1.1% | 0.77 | 50/60 = 83% [72%-91%] | 5/7 | 8/53 | 2/12 | $0.0041 | 30 |
| haiku-5-5 | final | 98% | 97% | 96% | 0.8% | 0.86 | 57/60 = 95% [86%-98%] | 6/7 | 2/53 | 8/12 | $0.0041 | 30 |
| opus-5-5 | first | 99% | 99% | 98% | 0.4% | 0.88 | 59/60 = 98% [91%-100%] | 7/7 | 1/53 | 7/12 | $0.0684 | 17 |
| opus-5-5 | final | 100% | 100% | 98% | 0.4% | 0.96 | 60/60 = 100% [94%-100%] | 7/7 | 0/53 | 12/12 | $0.0684 | 17 |

Columns: rooms matched by overlap (IoU >= 0.5); type accuracy on matched rooms; door F1 on room-to-room connections; rule verdicts = 5 rules x drawings, with a 95% Wilson interval; violations caught = rule failures in the answer key that the pipeline also reports; false alarms = failures it reports that the answer key does not have. 'first' = the model's first answer; 'final' = after verification and at most one retry with the specific problems. Cost and time include every call, so they are the same for both stages.