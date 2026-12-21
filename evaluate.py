import os, sys, joblib, numpy as np
from sklearn.metrics import confusion_matrix
from common import EMOTIONS, audio_features
from generate import generate, load

N = int(sys.argv[1]) if len(sys.argv) > 1 else 25
clf, model = joblib.load("classifier.joblib")["model"], load()
os.makedirs("samples", exist_ok=True)
true, pred = [], []
for i, name in enumerate(EMOTIONS):
    for j in range(N):
        path = f"samples/{name}_{j}.mid"
        generate(model, name, path)
        true.append(i)
        pred.append(clf.predict(audio_features(path)[None])[0])
print("Accuracy (chance = 0.25):", np.mean(np.array(true) == np.array(pred)))
print(confusion_matrix(true, pred, labels=range(4)))
