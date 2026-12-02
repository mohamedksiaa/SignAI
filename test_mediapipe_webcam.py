# test_mediapipe_webcam.py
# But : comme test_modele_webcam.py, mais la main est TROUVÉE et RECADRÉE automatiquement par MediaPipe.
# Rôle de chaque modèle :
#   - MediaPipe (Google, déjà entraîné) : trouve OÙ est la main dans l'image (21 points sur les doigts)
#   - NOTRE CNN (MobileNetV2 entraîné par nous) : dit QUELLE LETTRE fait la main recadrée
# Avantage : plus besoin du carré fixe -> la distance et le fond derrière comptent beaucoup moins.

import json
import os
import time
from collections import deque, Counter
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# --- 1) Charger NOTRE modèle (la lettre) ---
# On prend le modèle entraîné sur des images recadrées par MediaPipe (Cellule 20 du notebook) s'il est là,
# sinon l'ancien modèle par transfert. Les deux sont le MÊME CNN (MobileNetV2 + nos 29 classes).
FICHIER_MODELE = ("modele_asl_mediapipe.keras" if os.path.exists("modele_asl_mediapipe.keras")
                  else "modele_asl_transfert.keras")
modele = tf.keras.models.load_model(FICHIER_MODELE)
print("Fichier du modèle :", FICHIER_MODELE)
with open("classes.json") as f:
    classes = json.load(f)
TAILLE_MODELE = modele.input_shape[1]      # 128 pour le modèle par transfert
print("Modèle chargé, classes :", len(classes), "| taille des images :", TAILLE_MODELE)

# --- 2) Charger MediaPipe (la position de la main) ---
options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,   # mode vidéo : plus rapide, il suit la main d'une image à l'autre
    num_hands=1,                             # une seule main
    min_hand_detection_confidence=0.5)
detecteur = vision.HandLandmarker.create_from_options(options)
print("MediaPipe chargé")

MARGE = 0.35            # on agrandit le cadre de 35 % autour de la main (comme dans les images d'entraînement)
MIROIR_MODELE = True    # même réglage que test_modele_webcam.py

# --- Réglages de la stabilité (identiques à test_modele_webcam.py) ---
NB_IMAGES = 15
SEUIL_CONFIANCE = 0.80
SEUIL_VOTE = 0.70
IMAGES_POUR_VALIDER = 25

historique = deque(maxlen=NB_IMAGES)
texte = ""
lettre_en_cours, compteur = None, 0
debut = time.time()

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("❌ Impossible d'ouvrir la webcam")
    exit()

while True:
    ok, image = camera.read()
    if not ok:
        break
    image = cv2.flip(image, 1)                       # effet miroir pour l'affichage
    hauteur, largeur, _ = image.shape

    # --- 3) MediaPipe cherche la main ---
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    instant_ms = int((time.time() - debut) * 1000)   # le mode vidéo a besoin d'un temps qui augmente
    resultat = detecteur.detect_for_video(image_mp, instant_ms)

    lettre, confiance, couleur = "?", 0.0, (0, 165, 255)
    if not resultat.hand_landmarks:
        # Pas de main : on considère que c'est "nothing" et on vide le vote
        historique.clear()
        lettre = "nothing"
        cv2.putText(image, "Pas de main", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, couleur, 2)
    else:
        # --- 4) Calculer un CARRÉ autour des 21 points de la main ---
        points = resultat.hand_landmarks[0]
        xs = [p.x * largeur for p in points]          # MediaPipe donne des positions entre 0 et 1
        ys = [p.y * hauteur for p in points]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2     # centre de la main
        cote = max(max(xs) - min(xs), max(ys) - min(ys)) * (1 + 2 * MARGE)   # côté du carré + marge
        x1, y1 = int(max(cx - cote / 2, 0)), int(max(cy - cote / 2, 0))
        x2, y2 = int(min(cx + cote / 2, largeur)), int(min(cy + cote / 2, hauteur))

        # --- 5) Prétraitement : comme à l'entraînement ---
        zone = image[y1:y2, x1:x2]
        if zone.size > 0:
            if MIROIR_MODELE:
                zone = cv2.flip(zone, 1)
            zone = cv2.cvtColor(zone, cv2.COLOR_BGR2RGB)
            zone = cv2.resize(zone, (TAILLE_MODELE, TAILLE_MODELE))
            entree = np.expand_dims(zone.astype("float32"), axis=0)

            # --- 6) Notre CNN donne la lettre, puis vote sur les dernières images ---
            historique.append(modele(entree, training=False).numpy()[0])
            moyenne = np.mean(historique, axis=0)
            indice = int(np.argmax(moyenne))
            confiance = moyenne[indice]
            votes = Counter(int(np.argmax(p)) for p in historique)
            stable = (len(historique) == NB_IMAGES and confiance >= SEUIL_CONFIANCE
                      and votes[indice] / len(historique) >= SEUIL_VOTE)
            if stable:
                lettre, couleur = classes[indice], (0, 255, 0)

        cv2.rectangle(image, (x1, y1), (x2, y2), couleur, 2)
        cv2.putText(image, f"{lettre} ({confiance * 100:.0f}%)", (x1, max(y1 - 15, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, couleur, 2)

    # --- 7) Construire le texte : une lettre stable ~1 seconde est validée ---
    if lettre == lettre_en_cours and lettre not in ("?", "nothing"):
        compteur += 1
    else:
        lettre_en_cours, compteur = lettre, 0
    if compteur == IMAGES_POUR_VALIDER:
        if lettre == "space":
            texte += " "
        elif lettre == "del":
            texte = texte[:-1]
        else:
            texte += lettre

    cv2.putText(image, "Texte : " + texte, (20, hauteur - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imshow("SignAI + MediaPipe - q : quitter | c : effacer", image)

    touche = cv2.waitKey(1) & 0xFF
    if touche == ord("q"):
        break
    if touche == ord("c"):
        texte = ""

camera.release()
cv2.destroyAllWindows()
