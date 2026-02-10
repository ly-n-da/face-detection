Face Recognition – Training & Detection

Ce projet permet d’entraîner un modèle de reconnaissance faciale à partir d’un dossier d’images, puis d’utiliser ce modèle pour reconnaître des visages dans une image. Le projet est divisé en deux scripts :
- train_model.py : entraîne le modèle
- detect.py : utilise le modèle entraîné pour faire la détection

Installation :
1. Installer Python 3.8 ou plus.
2. Installer les bibliothèques nécessaires :
   pip install face_recognition
   pip install opencv-python
   pip install numpy
   pip install tqdm
   pip install pillow

Pour face_recognition, il faut installer dlib.
Sur Windows, télécharger le fichier depuis :
https://www.lfd.uci.edu/~gohlke/pythonlibs/#dlib
puis l’installer avec pip.

Structure du projet :
train_model.py
detect.py
model_face.npz (créé après entraînement)
dataface/ (dossier contenant les images classées par personne)

Utilisation :
1. Mettre vos sous-dossiers dans dataface/ :
   exemple :
   dataface/Personne1
   dataface/Personne2

2. Entraîner le modèle :
   python train_model.py

3. Lancer la détection :
   python detect.py
   Choisir une image, le script affiche les visages détectés.

Notes :
- Le modèle n’a pas besoin d’être ré-entraîné tant que le dataset ne change pas.
- Plus il y a d’images par personne, meilleure est la reconnaissance.
- Le système fonctionne uniquement sur des visages bien visibles.
