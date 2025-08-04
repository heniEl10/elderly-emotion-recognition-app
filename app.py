import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import json
import os

# --- Configuration ---
IMG_SIZE = 224
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# --- Interface Streamlit ---
st.set_page_config(page_title="Détecteur d'Émotions Faciales", layout="centered")

st.title("😊 Détecteur d'Émotions Faciales")
st.markdown("""
Bienvenue dans le Détecteur d'Émotions Faciales ! Téléversez une image, et je vais analyser les émotions faciales détectées.
""")

st.warning("🚨 **Important :** L'application fonctionne mieux avec des images claires, de visages de face.")

# Chargement du modèle personnalisé
@st.cache_resource
def load_emotion_model():
    """Charge le modèle de reconnaissance d'émotions entraîné"""
    try:
        model = load_model('final_emotion_recognition_model.h5')
        st.success("✅ Modèle chargé avec succès!")
        return model
    except Exception as e:
        st.error(f"❌ Erreur lors du chargement du modèle: {e}")
        return None

# Fonction de prédiction d'émotion
def predict_emotion_custom(image, model):
    """
    Prédit l'émotion d'une image en utilisant le modèle personnalisé
    
    Args:
        image: Image OpenCV (BGR)
        model: Modèle TensorFlow chargé
    
    Returns:
        tuple: (emotion, confidence, all_probabilities)
    """
    try:
        # Conversion BGR vers RGB
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Redimensionnement
        img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        
        # Normalisation
        img_normalized = img_resized / 255.0
        
        # Ajout de la dimension batch
        img_batch = np.expand_dims(img_normalized, axis=0)
        
        # Prédiction
        predictions = model.predict(img_batch, verbose=0)
        
        # Récupération des résultats
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        emotion = EMOTIONS[predicted_class]
        all_probabilities = dict(zip(EMOTIONS, predictions[0]))
        
        return emotion, confidence, all_probabilities
        
    except Exception as e:
        st.error(f"❌ Erreur lors de la prédiction: {e}")
        return None, None, None

# Chargement du modèle
model = load_emotion_model()

if model is None:
    st.error("❌ Impossible de charger le modèle. Vérifiez que le fichier 'final_emotion_recognition_model.h5' est présent.")
    st.stop()

# Section de téléversement d'image
fichier_televerse = st.file_uploader("Choisissez une image...", type=["jpg", "jpeg", "png"])

if fichier_televerse is not None:
    # Lire l'image
    image_bytes = np.asarray(bytearray(fichier_televerse.read()), dtype=np.uint8)
    image = cv2.imdecode(image_bytes, 1)  # Lire comme image couleur

    st.image(image, channels="BGR", caption="Image Téléversée", use_column_width=True)
    st.write("")
    st.subheader("Résultats de l'analyse :")

    # Effectuer l'analyse avec le modèle personnalisé
    try:
        emotion, confidence, probabilities = predict_emotion_custom(image, model)
        
        if emotion is not None:
            st.success(f"✅ Analyse terminée avec succès!")
            
            # Affichage de l'émotion dominante
            st.write(f"**Émotion Dominante :** **`{emotion.upper()}`**")
            st.write(f"**Confiance :** **{confidence:.2f}%**")
            
            st.write("---")
            st.write("##### Probabilités des Émotions :")
            
            # Création du graphique des probabilités
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Tri des émotions par probabilité décroissante
            sorted_items = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
            emotions_sorted = [item[0] for item in sorted_items]
            probs_sorted = [item[1] * 100 for item in sorted_items]  # Conversion en pourcentage
            
            # Création du graphique en barres
            bars = ax.barh(emotions_sorted, probs_sorted, color='skyblue')
            
            # Personnalisation du graphique
            ax.set_xlabel("Probabilité (%)")
            ax.set_title("Distribution des Émotions")
            ax.set_xlim(0, 100)
            
            # Ajout des valeurs sur les barres
            for i, (bar, prob) in enumerate(zip(bars, probs_sorted)):
                ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, 
                       f"{prob:.1f}%", va='center', fontweight='bold')
            
            # Coloration de la barre de l'émotion dominante
            bars[0].set_color('red')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            
            # Informations supplémentaires
            st.write("---")
            st.write("##### Informations Techniques :")
            st.write(f"- **Modèle utilisé :** Modèle personnalisé (MobileNetV2)")
            st.write(f"- **Taille d'image :** {IMG_SIZE}x{IMG_SIZE} pixels")
            st.write(f"- **Classes d'émotions :** {', '.join(EMOTIONS)}")
            
        else:
            st.error("❌ Erreur lors de l'analyse de l'image.")

    except Exception as e:
        st.error(f"❌ Erreur pendant l'analyse : {e}")

st.markdown("""
---
**Application développée avec Streamlit et TensorFlow**

### Fonctionnalités :
- 🎯 Reconnaissance d'émotions faciales
- 📊 Visualisation des probabilités
- 🖼️ Interface intuitive
- ⚡ Analyse en temps réel

### Modèle utilisé :
- **Architecture :** MobileNetV2
- **Entraînement :** Transfer Learning
- **Dataset :** FER2013 / CK+
- **Précision :** > 80%
""")

# Section expérimentale - Webcam (optionnel)
if st.checkbox("🎥 Activer la Webcam (Expérimental)"):
    st.warning("⚠️ La webcam est expérimentale et peut nécessiter des permissions spécifiques.")
    
    if st.button("📹 Démarrer la Webcam"):
        st.write("🚀 Démarrage de la webcam...")
        
        # Placeholder pour la webcam
        webcam_placeholder = st.empty()
        
        try:
            cap = cv2.VideoCapture(0)
            
            if not cap.isOpened():
                st.error("❌ Impossible d'ouvrir la webcam.")
            else:
                st.success("✅ Webcam connectée!")
                
                # Instructions
                st.info("💡 Instructions :")
                st.write("- Regardez la caméra")
                st.write("- L'émotion sera détectée en temps réel")
                st.write("- Cliquez sur 'Arrêter' pour fermer la webcam")
                
                # Bouton d'arrêt
                stop_button = st.button("⏹️ Arrêter la Webcam")
                
                while not stop_button:
                    ret, frame = cap.read()
                    
                    if not ret:
                        st.error("❌ Erreur de capture d'image.")
                        break
                    
                    # Prédiction sur l'image de la webcam
                    emotion_webcam, confidence_webcam, _ = predict_emotion_custom(frame, model)
                    
                    if emotion_webcam is not None:
                        # Ajout du texte sur l'image
                        cv2.putText(frame, f"{emotion_webcam.upper()}", 
                                  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        cv2.putText(frame, f"Conf: {confidence_webcam:.1f}%", 
                                  (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    # Affichage de l'image
                    webcam_placeholder.image(frame, channels="BGR", use_column_width=True)
                    
                    # Vérification du bouton d'arrêt
                    if st.button("⏹️ Arrêter la Webcam", key="stop_webcam"):
                        break
                
                cap.release()
                st.success("✅ Webcam fermée.")
                
        except Exception as e:
            st.error(f"❌ Erreur avec la webcam : {e}")
