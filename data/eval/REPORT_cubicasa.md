# Evaluation: cubicasa (6 drawings)

## Answer key: corrected

| Model | Stage | Rooms found | Room precision | Type acc. | Area err. (median) | Door F1 | Rule verdicts agree | Violations caught | False alarms | Verified | $/drawing | s/drawing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| haiku-5-5 | first | 81% | 69% | 96% | 11.1% | 0.63 | 23/30 = 77% [59%-88%] | 0/1 | 6/29 | 0/6 | $0.0053 | 42 |
| haiku-5-5 | final | 82% | 70% | 95% | 6.4% | 0.70 | 26/30 = 87% [70%-95%] | 0/1 | 3/29 | 3/6 | $0.0053 | 42 |
| opus-5-5 | first | 91% | 97% | 92% | 6.6% | 0.76 | 27/30 = 90% [74%-97%] | 0/1 | 2/29 | 1/6 | $0.0786 | 22 |
| opus-5-5 | final | 85% | 91% | 90% | 6.5% | 0.81 | 29/30 = 97% [83%-99%] | 0/1 | 0/29 | 6/6 | $0.0786 | 22 |

## Answer key: raw labels

| Model | Stage | Rooms found | Room precision | Type acc. | Area err. (median) | Door F1 | Rule verdicts agree | Violations caught | False alarms | Verified | $/drawing | s/drawing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| haiku-5-5 | first | 81% | 69% | 92% | 11.1% | 0.63 | 23/30 = 77% [59%-88%] | 0/1 | 6/29 | 0/6 | $0.0053 | 42 |
| haiku-5-5 | final | 82% | 70% | 91% | 6.4% | 0.70 | 26/30 = 87% [70%-95%] | 0/1 | 3/29 | 3/6 | $0.0053 | 42 |
| opus-5-5 | first | 91% | 97% | 87% | 6.6% | 0.76 | 27/30 = 90% [74%-97%] | 0/1 | 2/29 | 1/6 | $0.0786 | 22 |
| opus-5-5 | final | 85% | 91% | 85% | 6.5% | 0.81 | 29/30 = 97% [83%-99%] | 0/1 | 0/29 | 6/6 | $0.0786 | 22 |

Columns: rooms matched by overlap (IoU >= 0.5); type accuracy on matched rooms; door F1 on room-to-room connections; rule verdicts = 5 rules x drawings, with a 95% Wilson interval; violations caught = rule failures in the answer key that the pipeline also reports; false alarms = failures it reports that the answer key does not have. 'first' = the model's first answer; 'final' = after verification and at most one retry with the specific problems. Cost and time include every call, so they are the same for both stages.