# test_webcam.py
# But : vérifier qu'OpenCV arrive à lire la webcam

import cv2

# 0 = première webcam de l'ordinateur
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("❌ Impossible d'ouvrir la webcam")
    exit()

print("Webcam ouverte. Appuyez sur 'q' pour quitter.")

while True:
    # Lire une image (une "frame") de la webcam
    ok, image = camera.read()
    if not ok:
        print("❌ Impossible de lire une image")
        break

    # Effet miroir : plus naturel quand on se regarde
    image = cv2.flip(image, 1)

    # Afficher l'image dans une fenêtre
    cv2.imshow("Test webcam SignAI", image)

    # Quitter si on appuie sur 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Libérer la webcam et fermer la fenêtre
camera.release()
cv2.destroyAllWindows()