# verif_installation.py
# But : vérifier que toutes les bibliothèques sont bien installées

import sys
print("Version de Python :", sys.version)

import numpy as np
print("NumPy :", np.__version__)

import cv2
print("OpenCV :", cv2.__version__)

import streamlit as st
print("Streamlit :", st.__version__)

import tensorflow as tf
print("TensorFlow :", tf.__version__)

print("\n✅ Tout est installé correctement !")