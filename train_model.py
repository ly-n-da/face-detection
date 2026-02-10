import face_recognition
import os
import numpy as np
from tqdm import tqdm

def load_known_faces(dataset_path):
    known_face_encodings = []
    known_face_names = []

    for actor_name in tqdm(os.listdir(dataset_path), desc="Analyse des acteurs"):
        actor_dir = os.path.join(dataset_path, actor_name)

        if os.path.isdir(actor_dir):
            actor_encodings = []

            for filename in os.listdir(actor_dir):
                image_path = os.path.join(actor_dir, filename)

                try:
                    image = face_recognition.load_image_file(image_path)
                    encodings = face_recognition.face_encodings(image, num_jitters=1)

                    if len(encodings) > 0:
                        actor_encodings.append(encodings[0])

                except:
                    pass

            if actor_encodings:
                mean_encoding = np.mean(actor_encodings, axis=0)
                known_face_encodings.append(mean_encoding)
                known_face_names.append(actor_name.replace('_', ' '))

                print(f" -> {len(actor_encodings)} visages pour {actor_name}")

    return known_face_encodings, known_face_names

if __name__ == "__main__":
    DATASET_PATH = "dataface"
    print("\n entrainement du modele en cours...")
    encodings, names = load_known_faces(DATASET_PATH)
    if not encodings:
        print("Erreur : aucun visage trouve.")
        exit()
    np.savez("model_face.npz",
             encodings=np.array(encodings),
             names=np.array(names))

    print("\n Modele sauvegarder dans model_face.npz")
