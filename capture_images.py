# capture_images.py
# But : capturer NOS PROPRES images de signes avec la webcam,
#       rangées comme le dataset Kaggle (un dossier par classe)

import os
import time
import cv2

# --- Paramètres ---
PRENOM = input("Ton prénom : ").strip().lower()        # ⚠️ chaque membre met SON prénom (évite d'écraser les images des autres)
DOSSIER = "mes_images"    # dossier où seront rangées les images
TAILLE_ZONE = 300         # même carré que dans test_modele_webcam.py
MIROIR_MODELE = True      # même valeur que dans test_modele_webcam.py
INTERVALLE = 5            # on sauvegarde 1 image toutes les 5 frames (~6 images/seconde)

# Touches spéciales pour les 3 classes qui ne sont pas des lettres
TOUCHES_SPECIALES = {"0": "nothing", "1": "del", "2": "space"}

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("❌ Impossible d'ouvrir la webcam")
    exit()

classe = "A"            # classe sélectionnée au départ
enregistre = False      # est-ce qu'on est en train d'enregistrer ?
compteur_frames = 0

print("Lettres a-z = choisir la classe | 0 = nothing | 1 = del | 2 = space")
print("ESPACE = démarrer/arrêter l'enregistrement | Échap = quitter")

while True:
    ok, image = camera.read()
    if not ok:
        break
    image = cv2.flip(image, 1)   # effet miroir pour l'affichage

    # --- Zone de détection (identique au script de test) ---
    hauteur, largeur, _ = image.shape
    x1 = largeur - TAILLE_ZONE - 20
    y1 = 60
    x2 = x1 + TAILLE_ZONE
    y2 = y1 + TAILLE_ZONE

    # On découpe la zone AVANT de dessiner le rectangle
    # (.copy() = vraie copie, pour que le cadre dessiné ensuite n'apparaisse pas dans l'image sauvegardée)
    zone = image[y1:y2, x1:x2].copy()
    if MIROIR_MODELE:
        zone = cv2.flip(zone, 1)

    dossier_classe = os.path.join(DOSSIER, classe)

    # --- Sauvegarde automatique pendant l'enregistrement ---
    if enregistre:
        compteur_frames += 1
        if compteur_frames % INTERVALLE == 0:
            os.makedirs(dossier_classe, exist_ok=True)
            # Nom unique : prénom + heure en millisecondes
            nom_fichier = f"{PRENOM}_{int(time.time() * 1000)}.jpg"
            # On sauvegarde en 200x200, comme les images du dataset Kaggle
            cv2.imwrite(os.path.join(dossier_classe, nom_fichier), cv2.resize(zone, (200, 200)))

    # Nombre d'images déjà enregistrées pour cette classe
    nb_images = len(os.listdir(dossier_classe)) if os.path.exists(dossier_classe) else 0

    # --- Affichage ---
    couleur = (0, 0, 255) if enregistre else (0, 255, 0)    # rouge = enregistrement, vert = pause (BGR)
    cv2.rectangle(image, (x1, y1), (x2, y2), couleur, 2)
    cv2.putText(image, f"Classe : {classe}  |  images : {nb_images}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, couleur, 2)
    etat = "ENREGISTREMENT..." if enregistre else "ESPACE pour enregistrer"
    cv2.putText(image, etat, (10, hauteur - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, couleur, 2)
    cv2.imshow("SignAI - capture d'images (Echap pour quitter)", image)

    # --- Gestion du clavier ---
    touche = cv2.waitKey(1) & 0xFF
    if touche == 27:                  # Échap
        break
    elif touche == 32:                # Barre espace
        enregistre = not enregistre
    elif touche != 255:               # 255 = aucune touche pressée
        caractere = chr(touche)
        if caractere.isalpha():
            classe = caractere.upper()          # 'a' -> 'A'
            enregistre = False                  # on arrête l'enregistrement en changeant de classe
        elif caractere in TOUCHES_SPECIALES:
            classe = TOUCHES_SPECIALES[caractere]
            enregistre = False

camera.release()
cv2.destroyAllWindows()
print("Terminé. Images enregistrées dans :", DOSSIER)