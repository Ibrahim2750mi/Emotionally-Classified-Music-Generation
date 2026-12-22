# Results (EMOPIA 2.2, split by song)

Classifier (Random Forest): 63% accuracy on 199 test clips (chance 25%).
F1: happy 0.63, angry 0.57, sad 0.49, calm 0.74.

Generator (emotion-conditioned LSTM, 200 epochs, final loss 1.77):
25 clips per emotion, judged by the classifier: 59% match (chance 25%).

| Intended \ Heard | happy | angry | sad | calm |
|---|---|---|---|---|
| happy | 14 | 5 | 2 | 4 |
| angry | 2 | 18 | 0 | 5 |
| sad | 0 | 1 | 5 | 19 |
| calm | 1 | 2 | 0 | 22 |

Limitations: the judge is itself only 63% accurate, and generated sad
music is mostly heard as calm.
