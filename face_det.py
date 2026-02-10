import face_recognition
import numpy as np
import cv2
import tkinter as tk
from tkinter import filedialog

def choisir_image():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    filetypes = [
        ("Fichiers image", "*.jpg *.jpeg *.png *.bmp *.gif"),
        ("Tous les fichiers", "*.*")
    ]

    path = filedialog.askopenfilename(title="Choisir une image", filetypes=filetypes)
    root.destroy()
    return path


def recognize_faces(image_path, known_encodings, known_names):
    print(f"\nAnalyse de l'image : {image_path}")

    image = face_recognition.load_image_file(image_path)
    face_locations = face_recognition.face_locations(image)
    face_encodings = face_recognition.face_encodings(image, face_locations)

    img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    for (top, right, bottom, left), encoding in zip(face_locations, face_encodings):
        distances = face_recognition.face_distance(known_encodings, encoding)
        best = np.argmin(distances)

        if distances[best] < 0.5:
            name = known_names[best]
        else:
            name = "Inconnu"

        cv2.rectangle(img_bgr, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(img_bgr, name, (left, bottom - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    cv2.imshow("Resultat", img_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    data = np.load("model_face.npz", allow_pickle=True)
    known_encodings = data["encodings"]
    known_names = data["names"]
    img_path = choisir_image()
    if img_path:
        recognize_faces(img_path, known_encodings, known_names)
    else:
        print("aucune image selectionner.")
