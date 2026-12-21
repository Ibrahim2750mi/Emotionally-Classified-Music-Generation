import sys, joblib, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from common import EMOTIONS, list_clips, audio_features

paths, y, songs = list_clips(sys.argv[1])
X = np.stack([audio_features(p) for p in paths])
train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(X, y, songs))
clf = RandomForestClassifier(n_estimators=500, random_state=42).fit(X[train], y[train])
pred = clf.predict(X[test])
print(classification_report(y[test], pred, labels=range(4), target_names=EMOTIONS, zero_division=0))
print(confusion_matrix(y[test], pred, labels=range(4)))
joblib.dump({"model": clf, "test_songs": sorted(set(songs[test]))}, "classifier.joblib")
