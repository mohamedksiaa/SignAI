# test_modele_webcam.py
# But : tester le modèle entraîné en direct avec la webcam (avant de faire l'interface Streamlit)
# Version "stable" : on ne croit plus une seule image, on fait un VOTE sur les dernières images.

import json
from collections import deque, Counter
import cv2
import numpy as np
import tensorflow as tf

# --- 1) Charger le modèle et la liste des classes ---
modele = tf.keras.models.load_model("modele_asl_transfert.keras")   # transfert MobileNetV2 (128x128) : meilleur modèle
with open("classes.json") as f:
    classes = json.load(f)          # ['A', 'B', ..., 'nothing', 'space']
TAILLE_MODELE = modele.input_shape[1]   # taille attendue par le modèle (64, 96 ou 128) : lue automatiquement
print("Modèle chargé, classes :", len(classes), "| taille des images :", TAILLE_MODELE)

TAILLE_ZONE = 300       # taille du carré de détection, en pixels (touches + et - pour la changer)
MIROIR_MODELE = True    # voir l'explication plus bas

# --- Réglages de la stabilité (on peut les ajuster) ---
NB_IMAGES = 15          # on vote sur les 15 dernières images (environ 0,5 seconde)
SEUIL_CONFIANCE = 0.80  # la lettre doit avoir au moins 80 % de probabilité MOYENNE
SEUIL_VOTE = 0.70       # et gagner au moins 70 % des votes (11 images sur 15)
IMAGES_POUR_VALIDER = 25  # une lettre stable pendant ~1 seconde est ajoutée au texte

historique = deque(maxlen=NB_IMAGES)   # les probabilités des dernières images (la plus ancienne sort toute seule)
texte = ""                             # le mot / la phrase construit(e) lettre par lettre
lettre_en_cours, compteur = None, 0    # pour savoir depuis combien d'images la même lettre est stable

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("❌ Impossible d'ouvrir la webcam")
    exit()

while True:
    ok, image = camera.read()
    if not ok:
        break

    # Effet miroir pour l'AFFICHAGE (plus naturel pour l'utilisateur)
    image = cv2.flip(image, 1)

    # --- 2) Définir la zone de détection (carré en haut à droite) ---
    hauteur, largeur, _ = image.shape
    x1 = largeur - TAILLE_ZONE - 20
    y1 = 60
    x2 = x1 + TAILLE_ZONE
    y2 = y1 + TAILLE_ZONE

    # --- 3) Prétraitement : EXACTEMENT comme à l'entraînement ---
    zone = image[y1:y2, x1:x2]                         # découper le carré
    if MIROIR_MODELE:
        zone = cv2.flip(zone, 1)                       # remettre dans le sens "caméra" (comme le dataset)
    zone = cv2.cvtColor(zone, cv2.COLOR_BGR2RGB)       # BGR -> RGB
    zone = cv2.resize(zone, (TAILLE_MODELE, TAILLE_MODELE))   # même taille qu'à l'entraînement
    entree = np.expand_dims(zone.astype("float32"), axis=0)   # (1, taille, taille, 3)

    # --- 4) Prédiction sur l'image actuelle ---
    probas = modele(entree, training=False).numpy()[0]
    historique.append(probas)

    # --- 5) Lissage : moyenne des probabilités + vote sur les dernières images ---
    moyenne = np.mean(historique, axis=0)              # probabilité moyenne de chaque lettre
    indice = int(np.argmax(moyenne))
    confiance = moyenne[indice]
    votes = Counter(int(np.argmax(p)) for p in historique)   # combien d'images ont "voté" pour chaque lettre
    part_votes = votes[indice] / len(historique)

    stable = (len(historique) == NB_IMAGES
              and confiance >= SEUIL_CONFIANCE
              and part_votes >= SEUIL_VOTE)
    lettre = classes[indice] if stable else "?"        # "?" = le modèle n'est pas assez sûr : on n'affiche rien de faux

    # --- 6) Construire le texte : une lettre stable ~1 seconde est validée ---
    if lettre == lettre_en_cours and lettre != "?":
        compteur += 1
    else:
        lettre_en_cours, compteur = lettre, 0
    if compteur == IMAGES_POUR_VALIDER:                # on valide UNE seule fois par geste
        if lettre == "space":
            texte += " "
        elif lettre == "del":
            texte = texte[:-1]
        elif lettre != "nothing":
            texte += lettre

    # --- 7) Affichage ---
    couleur = (0, 255, 0) if stable else (0, 165, 255)     # vert = sûr, orange = hésite
    cv2.rectangle(image, (x1, y1), (x2, y2), couleur, 2)
    cv2.putText(image, f"{lettre} ({confiance * 100:.0f}%)", (x1, y1 - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 1, couleur, 2)
    # petite barre qui se remplit pendant la validation de la lettre
    if lettre != "?":
        cv2.rectangle(image, (x1, y2 + 10), (x1 + int(TAILLE_ZONE * min(compteur, IMAGES_POUR_VALIDER) / IMAGES_POUR_VALIDER), y2 + 20), couleur, -1)
    cv2.putText(image, "Texte : " + texte, (20, hauteur - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imshow("SignAI - q : quitter | c : effacer | + / - : taille du carre", image)

    touche = cv2.waitKey(1) & 0xFF
    if touche == ord("q"):
        break
    if touche == ord("c"):                             # effacer le texte
        texte = ""
    # Carré réglable : la main doit REMPLIR le carré, comme dans les images d'entraînement
    if touche in (ord("+"), ord("=")):                 # agrandir (main proche de la webcam)
        TAILLE_ZONE = min(TAILLE_ZONE + 20, 420)
        historique.clear()                             # on repart de zéro pour le vote
    if touche == ord("-"):                             # réduire (main plus loin de la webcam)
        TAILLE_ZONE = max(TAILLE_ZONE - 20, 140)
        historique.clear()

camera.release()
cv2.destroyAllWindows()
