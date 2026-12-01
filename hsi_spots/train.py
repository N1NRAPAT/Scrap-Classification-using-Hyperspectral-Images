from pathlib import Path
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import load_image, load_training_pixels, find_spots


'''
    # First edit @ 1 Dec 2026

    Train.py right now is just a prototype for training a model on the training pixels. 
    It is not meant to be used as a final model, but rather to demonstrate how to train 
    a model and evaluate it on held-out samples.
'''

def new_model():
    # Step 5: scaling -> PCA -> SVM
    return make_pipeline(StandardScaler(), PCA(n_components=15),
                         SVC(C=10, probability=True, class_weight="balanced",
                             random_state=0))


files = sorted(Path("data").glob("*/*.hdr"))
if not files:
    raise SystemExit("No .hdr files found in data/<class name>/")

X, y, groups, file_id = [], [], [], []
for i, f in enumerate(files):
    Xi, yi = load_training_pixels(f)
    X.append(Xi)
    y.append(yi)
    # shots named sample__1, sample__2 stay together
    groups += [f"{f.parent.name}/{f.stem.split('__')[0]}"] * len(yi)
    file_id += [i] * len(yi)
X, y = np.vstack(X), np.concatenate(y)
groups, file_id = np.array(groups), np.array(file_id)
print("Training pixels:", dict(zip(*[a.tolist() for a in np.unique(y, return_counts=True)])))

# Step 6: leave one sample out
pred = np.empty_like(y)
for tr, te in LeaveOneGroupOut().split(X, y, groups):
    m = new_model().fit(X[tr], y[tr])
    pred[te] = m.predict(X[te])
    for i in np.unique(file_id[te]):
        found = find_spots(m, *load_image(files[i]))
        text = ", ".join(f"{k}: {v[1]} spots" for k, v in found.items())
        print(f"{files[i]} -> {text or 'clean'}")

print("\nPixel results on held-out samples")
print(classification_report(y, pred, zero_division=0))

Path("out").mkdir(exist_ok=True)
joblib.dump(new_model().fit(X, y), "out/model.joblib")
print("Saved out/model.joblib")
