import face_recognition
import pickle
import os

DATASET_DIR = "enroll_photos"
MAX_PEOPLE = 10        # how many people to enroll from the dataset
MAX_PHOTOS = 5         # photos used per person
PREFIX = "ds_"         # marks dataset people so they are easy to tell apart

# Load existing enrolled faces if the file already exists
if os.path.exists("known_faces.pkl"):
    with open("known_faces.pkl", "rb") as f:
        known_faces = pickle.load(f)
else:
    known_faces = {}

if not os.path.isdir(DATASET_DIR):
    print(f"Folder '{DATASET_DIR}' not found.")
    raise SystemExit

people_done = 0

for person in sorted(os.listdir(DATASET_DIR)):
    if people_done >= MAX_PEOPLE:
        break

    person_path = os.path.join(DATASET_DIR, person)
    if not os.path.isdir(person_path):
        continue

    encodings_list = []

    for file_name in sorted(os.listdir(person_path)):
        if len(encodings_list) >= MAX_PHOTOS:
            break
        if not file_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        image_path = os.path.join(person_path, file_name)
        image = face_recognition.load_image_file(image_path)
        face_locations = face_recognition.face_locations(image)

        if len(face_locations) != 1:
            print(f"Skipped {image_path}: found {len(face_locations)} faces (need exactly 1)")
            continue

        encodings_list.append(face_recognition.face_encodings(image, face_locations)[0])

    if len(encodings_list) > 0:
        known_faces[PREFIX + person] = encodings_list
        people_done += 1
        print(f"{PREFIX + person}: enrolled with {len(encodings_list)} photos")
    else:
        print(f"{person}: no valid photos, skipped")

with open("known_faces.pkl", "wb") as f:
    pickle.dump(known_faces, f)

print(f"Done! {people_done} people enrolled from the dataset.")