import pickle
import numpy as np

with open("known_faces.pkl", "rb") as f:
    known_faces = pickle.load(f)

print("Enrolled students:")
for name, encodings in known_faces.items():
    # old format: a single encoding (1D array) counts as 1 photo
    if isinstance(encodings, np.ndarray) and encodings.ndim == 1:
        count = 1
    else:
        count = len(encodings)
    print(f"- {name}: {count} photos enrolled")

print(f"\nTotal students: {len(known_faces)}")