# test_modele_webcam.py
# But : tester le modèle entraîné en direct avec la webcam (avant de faire l'interface Streamlit)

import json
import cv2
import numpy as np
import tensorflow as tf

# --- 1) Charger le modèle et la liste des classes ---
modele = tf.keras.models.load_model("modele_asl.keras")
with open("classes.json") as f:
    classes = json.load(f)          # ['A', 'B', ..., 'nothing', 'space']
print("Modèle chargé, classes :", len(classes))

TAILLE_ZONE = 300       # taille du carré de détection, en pixels
MIROIR_MODELE = True    # voir l'explication plus bas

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
    zone = cv2.resize(zone, (64, 64))                  # 64x64
    entree = np.expand_dims(zone.astype("float32"), axis=0)   # (1, 64, 64, 3)

    # --- 4) Prédiction ---
    # modele(...) est plus rapide que modele.predict(...) pour UNE seule image en boucle
    probas = modele(entree, training=False).numpy()[0]
    indice = int(np.argmax(probas))
    lettre = classes[indice]
    confiance = probas[indice] * 100

    # --- 5) Affichage ---
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(image, f"{lettre} ({confiance:.0f}%)", (x1, y1 - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("SignAI - test du modele (q pour quitter)", image)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()