# app_signai.py
# Interface graphique de SignAI (Tkinter, déjà inclus avec Python : rien à installer).
# Même cerveau que test_mediapipe_webcam.py :
#   - MediaPipe trouve OÙ est la main et on la recadre
#   - NOTRE CNN (MobileNetV2) dit QUELLE lettre est faite
# Lancer :  python app_signai.py   (avec le venv activé, dans le dossier Sign-Ai)

import json
import os
import time
import tkinter as tk
from tkinter import ttk
from collections import deque, Counter

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageTk

# ---------------- 1) Charger les modèles ----------------
FICHIER_MODELE = ("modele_asl_mediapipe.keras" if os.path.exists("modele_asl_mediapipe.keras")
                  else "modele_asl_transfert.keras")
modele = tf.keras.models.load_model(FICHIER_MODELE)
with open("classes.json") as f:
    classes = json.load(f)
TAILLE_MODELE = modele.input_shape[1]

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO, num_hands=1, min_hand_detection_confidence=0.5)
detecteur = vision.HandLandmarker.create_from_options(options)

# ---------------- 2) Réglages (identiques au script webcam) ----------------
MARGE = 0.35
MIROIR_MODELE = True
NB_IMAGES = 15            # vote sur les 15 dernières images
SEUIL_CONFIANCE = 0.80    # confiance minimale pour afficher une lettre
SEUIL_VOTE = 0.70         # 70 % des images doivent être d'accord
IMAGES_POUR_VALIDER = 25  # ~1 seconde stable = lettre ajoutée au texte

# Couleurs de l'interface
FOND, PANNEAU, TEXTE_CLAIR = "#1e1f26", "#2a2c36", "#f2f2f2"
VERT, ORANGE, GRIS = "#3ddc84", "#ffa500", "#8a8d99"


class AppSignAI:
    def __init__(self, fenetre):
        self.fenetre = fenetre
        fenetre.title("SignAI - Reconnaissance de l'alphabet ASL")
        fenetre.configure(bg=FOND)
        fenetre.protocol("WM_DELETE_WINDOW", self.quitter)

        # État de la reconnaissance
        self.historique = deque(maxlen=NB_IMAGES)
        self.texte = ""
        self.lettre_en_cours, self.compteur = None, 0
        self.debut = time.time()
        self.en_pause = False

        self.camera = cv2.VideoCapture(0)
        self.construire_interface()
        if not self.camera.isOpened():
            self.etat.config(text="❌ Impossible d'ouvrir la webcam", fg=ORANGE)
            return
        self.boucle()

    # ---------------- 3) Construction de la fenêtre ----------------
    def construire_interface(self):
        titre = tk.Label(self.fenetre, text="SignAI", font=("Segoe UI", 26, "bold"), bg=FOND, fg=VERT)
        titre.grid(row=0, column=0, columnspan=2, pady=(10, 0))
        sous_titre = tk.Label(self.fenetre, text="Reconnaissance de l'alphabet de la langue des signes (ASL) par webcam",
                              font=("Segoe UI", 11), bg=FOND, fg=GRIS)
        sous_titre.grid(row=1, column=0, columnspan=2, pady=(0, 10))

        # Zone vidéo (à gauche)
        self.video = tk.Label(self.fenetre, bg="black")
        self.video.grid(row=2, column=0, rowspan=2, padx=15, pady=5)

        # Panneau de droite
        panneau = tk.Frame(self.fenetre, bg=PANNEAU, padx=20, pady=15)
        panneau.grid(row=2, column=1, sticky="n", padx=(0, 15), pady=5)

        tk.Label(panneau, text="Lettre reconnue", font=("Segoe UI", 12), bg=PANNEAU, fg=GRIS).pack()
        self.grande_lettre = tk.Label(panneau, text="-", font=("Segoe UI", 90, "bold"),
                                      width=4, bg=PANNEAU, fg=ORANGE)
        self.grande_lettre.pack()

        tk.Label(panneau, text="Confiance", font=("Segoe UI", 10), bg=PANNEAU, fg=GRIS).pack(anchor="w")
        self.barre_confiance = ttk.Progressbar(panneau, length=260, maximum=100)
        self.barre_confiance.pack(pady=(0, 4))
        self.texte_confiance = tk.Label(panneau, text="0 %", font=("Segoe UI", 10), bg=PANNEAU, fg=TEXTE_CLAIR)
        self.texte_confiance.pack()

        tk.Label(panneau, text="Validation de la lettre", font=("Segoe UI", 10), bg=PANNEAU, fg=GRIS).pack(anchor="w", pady=(8, 0))
        self.barre_validation = ttk.Progressbar(panneau, length=260, maximum=IMAGES_POUR_VALIDER)
        self.barre_validation.pack()

        tk.Label(panneau, text="Top 3 du modèle", font=("Segoe UI", 10), bg=PANNEAU, fg=GRIS).pack(anchor="w", pady=(10, 0))
        self.top3 = tk.Label(panneau, text="", font=("Consolas", 11), justify="left", bg=PANNEAU, fg=TEXTE_CLAIR)
        self.top3.pack(anchor="w")

        self.etat = tk.Label(panneau, text="", font=("Segoe UI", 10, "italic"), bg=PANNEAU, fg=GRIS)
        self.etat.pack(pady=(10, 0))

        # Zone du texte construit (en bas)
        bas = tk.Frame(self.fenetre, bg=FOND)
        bas.grid(row=4, column=0, columnspan=2, sticky="we", padx=15, pady=10)
        tk.Label(bas, text="Texte :", font=("Segoe UI", 14, "bold"), bg=FOND, fg=TEXTE_CLAIR).pack(side="left")
        self.zone_texte = tk.Label(bas, text="", font=("Consolas", 22, "bold"), bg=PANNEAU, fg=VERT,
                                   anchor="w", width=34, padx=10)
        self.zone_texte.pack(side="left", padx=10)

        # Boutons
        boutons = tk.Frame(self.fenetre, bg=FOND)
        boutons.grid(row=5, column=0, columnspan=2, pady=(0, 10))
        style = dict(font=("Segoe UI", 11, "bold"), width=12, relief="flat", cursor="hand2")
        tk.Button(boutons, text="Espace", command=self.ajouter_espace, bg="#3a3d4a", fg=TEXTE_CLAIR, **style).pack(side="left", padx=5)
        tk.Button(boutons, text="⌫ Supprimer", command=self.supprimer, bg="#3a3d4a", fg=TEXTE_CLAIR, **style).pack(side="left", padx=5)
        tk.Button(boutons, text="Effacer tout", command=self.effacer, bg="#3a3d4a", fg=TEXTE_CLAIR, **style).pack(side="left", padx=5)
        self.bouton_pause = tk.Button(boutons, text="⏸ Pause", command=self.pause, bg="#3a3d4a", fg=TEXTE_CLAIR, **style)
        self.bouton_pause.pack(side="left", padx=5)
        tk.Button(boutons, text="Quitter", command=self.quitter, bg="#c0392b", fg="white", **style).pack(side="left", padx=5)

        pied = tk.Label(self.fenetre, text=f"Modèle : {FICHIER_MODELE}  |  MediaPipe Hand Landmarker  |  29 classes",
                        font=("Segoe UI", 9), bg=FOND, fg=GRIS)
        pied.grid(row=6, column=0, columnspan=2, pady=(0, 8))

    # ---------------- 4) Boutons ----------------
    def ajouter_espace(self):
        self.texte += " "
        self.zone_texte.config(text=self.texte)

    def supprimer(self):
        self.texte = self.texte[:-1]
        self.zone_texte.config(text=self.texte)

    def effacer(self):
        self.texte = ""
        self.zone_texte.config(text="")

    def pause(self):
        self.en_pause = not self.en_pause
        self.bouton_pause.config(text="▶ Reprendre" if self.en_pause else "⏸ Pause")

    def quitter(self):
        self.camera.release()
        self.fenetre.destroy()

    # ---------------- 5) Boucle : une image webcam toutes les ~15 ms ----------------
    def boucle(self):
        ok, image = self.camera.read()
        if ok:
            image = cv2.flip(image, 1)
            if not self.en_pause:
                self.analyser(image)
            # Afficher l'image dans la fenêtre (OpenCV = BGR, Tkinter = RGB)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.video.config(image=photo)
            self.video.image = photo          # garder une référence, sinon l'image disparaît
        self.fenetre.after(15, self.boucle)

    def analyser(self, image):
        hauteur, largeur, _ = image.shape
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resultat = detecteur.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                              int((time.time() - self.debut) * 1000))
        lettre, confiance, couleur = "?", 0.0, (0, 165, 255)

        if not resultat.hand_landmarks:
            self.historique.clear()
            lettre = "nothing"
            self.etat.config(text="Pas de main détectée")
            self.top3.config(text="")
        else:
            self.etat.config(text="Main détectée ✋")
            # Carré autour des 21 points de la main
            pts = resultat.hand_landmarks[0]
            xs = [p.x * largeur for p in pts]
            ys = [p.y * hauteur for p in pts]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            cote = max(max(xs) - min(xs), max(ys) - min(ys)) * (1 + 2 * MARGE)
            x1, y1 = int(max(cx - cote / 2, 0)), int(max(cy - cote / 2, 0))
            x2, y2 = int(min(cx + cote / 2, largeur)), int(min(cy + cote / 2, hauteur))
            zone = image[y1:y2, x1:x2]
            if zone.size > 0:
                if MIROIR_MODELE:
                    zone = cv2.flip(zone, 1)
                zone = cv2.resize(cv2.cvtColor(zone, cv2.COLOR_BGR2RGB), (TAILLE_MODELE, TAILLE_MODELE))
                self.historique.append(modele(np.expand_dims(zone.astype("float32"), 0), training=False).numpy()[0])
                moyenne = np.mean(self.historique, axis=0)
                indice = int(np.argmax(moyenne))
                confiance = float(moyenne[indice])
                votes = Counter(int(np.argmax(p)) for p in self.historique)
                if (len(self.historique) == NB_IMAGES and confiance >= SEUIL_CONFIANCE
                        and votes[indice] / len(self.historique) >= SEUIL_VOTE):
                    lettre, couleur = classes[indice], (0, 220, 120)
                # Top 3 des lettres les plus probables
                meilleurs = np.argsort(moyenne)[::-1][:3]
                self.top3.config(text="\n".join(f"{classes[i]:8s} {moyenne[i] * 100:5.1f} %" for i in meilleurs))
            cv2.rectangle(image, (x1, y1), (x2, y2), couleur, 3)

        # Mise à jour du panneau
        affichage = {"space": "␣", "del": "⌫", "nothing": "-"}.get(lettre, lettre)
        self.grande_lettre.config(text=affichage, fg=VERT if couleur == (0, 220, 120) else ORANGE)
        self.barre_confiance["value"] = confiance * 100
        self.texte_confiance.config(text=f"{confiance * 100:.0f} %")

        # Construire le texte : une lettre stable ~1 seconde est ajoutée
        if lettre == self.lettre_en_cours and lettre not in ("?", "nothing"):
            self.compteur += 1
        else:
            self.lettre_en_cours, self.compteur = lettre, 0
        self.barre_validation["value"] = min(self.compteur, IMAGES_POUR_VALIDER)
        if self.compteur == IMAGES_POUR_VALIDER:
            if lettre == "space":
                self.texte += " "
            elif lettre == "del":
                self.texte = self.texte[:-1]
            else:
                self.texte += lettre
            self.zone_texte.config(text=self.texte)


if __name__ == "__main__":
    racine = tk.Tk()
    AppSignAI(racine)
    racine.mainloop()
