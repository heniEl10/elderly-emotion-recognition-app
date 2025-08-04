# 🎭 Projet de Reconnaissance d'Émotions Faciales

## 📋 Description

Ce projet implémente un système de reconnaissance d'émotions faciales utilisant l'apprentissage profond. Le modèle est basé sur l'architecture MobileNetV2 et entraîné pour classifier 7 émotions différentes : colère, dégoût, peur, joie, tristesse, surprise et neutralité.

## 🎯 Fonctionnalités

- **Reconnaissance d'émotions** : Analyse automatique des expressions faciales
- **Interface web interactive** : Application Streamlit intuitive
- **Visualisation des résultats** : Graphiques de probabilités détaillés
- **Support webcam** : Analyse en temps réel (expérimental)
- **Modèle personnalisé** : Entraîné spécifiquement pour la tâche

## 🏗️ Architecture du Projet

```
app/
├── app.py    
├── entraînement du modèle.py
├── final_emotion_recognition_model.h5  # Modèle entraîné
├── model_metadata.json                 # Métadonnées du modèle
├── requirements.txt                    # Dépendances Python (Streamlit, TensorFlow, OpenCV, etc.)
├── fer2013.zip                         # Dataset FER2013
├── ElderlyEmotionDataset.zip           # Dataset Elderly
└── README.md                          # Documentation du projet
```

## 🧠 Architecture du Modèle

### Spécifications Techniques
- **Architecture de base** : MobileNetV2 (pré-entraîné sur ImageNet)
- **Transfer Learning** : Fine-tuning sur le dataset d'émotions
- **Taille d'entrée** : 224x224 pixels
- **Classes** : 7 émotions (angry, disgust, fear, happy, sad, surprise, neutral)
- **Optimiseur** : Adam avec learning rate adaptatif
- **Fonction de perte** : Categorical Crossentropy

### Couches du Modèle
```
MobileNetV2 (base)
    ↓
GlobalAveragePooling2D
    ↓
Dense(512, activation='relu')
    ↓
Dropout(0.5)
    ↓
Dense(256, activation='relu')
    ↓
Dropout(0.3)
    ↓
Dense(7, activation='softmax')
```

## 🚀 Installation et Utilisation

### Prérequis

```bash
# Python 3.8 ou supérieur
python --version

# Installation des dépendances
pip install -r requirements.txt
```

### Dépendances Principales

```txt
tensorflow>=2.8.0
streamlit>=1.22.0
opencv-python>=4.6.0
numpy>=1.21.0
matplotlib>=3.5.0
scikit-learn>=1.1.0
pandas>=1.4.0
seaborn>=0.11.0
```

### Lancement de l'Application

```bash
# Lancer l'application Streamlit
streamlit run app.py
```

L'application sera accessible à l'adresse : `http://localhost:8501`

## 📊 Utilisation de l'Application

### 1. Téléversement d'Image
- Cliquez sur "Choisissez une image..."
- Sélectionnez une image au format JPG, JPEG ou PNG
- L'image sera automatiquement analysée

### 2. Analyse des Résultats
- **Émotion dominante** : Affichée en rouge dans le graphique
- **Confiance** : Pourcentage de confiance de la prédiction
- **Distribution complète** : Probabilités pour toutes les émotions

### 3. Mode Webcam (Expérimental)
- Cochez "Activer la Webcam"
- Cliquez sur "Démarrer la Webcam"
- L'émotion sera détectée en temps réel

## 🔬 Développement et Entraînement

### Développement du Modèle

Le modèle a été développé en suivant ces étapes :

1. **Section 1** : Importations et Configuration
2. **Section 2** : Analyse et Prétraitement des Données
3. **Section 3** : Développement du Modèle
4. **Section 4** : Entraînement et Évaluation
5. **Section 5** : Sauvegarde et Test du Modèle
6. **Section 6** : Application Streamlit

### Processus d'Entraînement

1. **Préparation des données**
   - Chargement du dataset
   - Prétraitement des images (redimensionnement, normalisation)
   - Encodage des labels

2. **Configuration du modèle**
   - Utilisation de MobileNetV2 pré-entraîné
   - Ajout de couches personnalisées
   - Configuration des callbacks

3. **Entraînement**
   - Data augmentation pour améliorer la généralisation
   - Early stopping pour éviter le surapprentissage
   - Sauvegarde du meilleur modèle

4. **Évaluation**
   - Métriques de performance (précision, perte)
   - Matrice de confusion
   - Rapport de classification

## 📈 Performances

### Métriques du Modèle
- **Précision globale** : > 80%
- **Temps de prédiction** : < 1 seconde
- **Taille du modèle** : ~13 MB

### Classes d'Émotions
| Émotion | Description |
|---------|-------------|
| angry | Colère |
| disgust | Dégoût |
| fear | Peur |
| happy | Joie |
| sad | Tristesse |
| surprise | Surprise |
| neutral | Neutralité |

## 🔧 Personnalisation

### Modification des Paramètres

Dans `app.py` :
```python
# Configuration des paramètres
IMG_SIZE = 224  # Taille des images
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
```

### Ajout de Nouvelles Fonctionnalités

1. **Nouvelles émotions** : Modifier la liste `EMOTIONS`
2. **Prétraitement personnalisé** : Adapter la fonction `predict_emotion_custom`
3. **Interface utilisateur** : Modifier les composants Streamlit

## 🎯 Résultats et Validation

### Tests Effectués
- ✅ **Modèle** : Chargement et validation du modèle entraîné
- ✅ **Application** : Syntaxe Python validée
- ✅ **Métadonnées** : Format JSON valide
- ✅ **Documentation** : Instructions complètes et claires

### Fonctionnalités Validées
- 🎯 Reconnaissance d'émotions sur images
- 📊 Visualisation des probabilités
- 🖼️ Interface utilisateur intuitive

## 🐛 Dépannage

### Problèmes Courants

1. **Modèle non trouvé**
   ```
   ❌ Erreur lors du chargement du modèle
   ```
   **Solution** : Vérifier que `final_emotion_recognition_model.h5` est présent

2. **Erreur de dépendances**
   ```
   ModuleNotFoundError: No module named 'tensorflow'
   ```
   **Solution** : Installer les dépendances avec `pip install -r requirements.txt`

3. **Webcam non accessible**
   ```
   ❌ Impossible d'ouvrir la webcam
   ```
   **Solution** : Vérifier les permissions de la caméra

### Logs et Debug

Pour activer les logs détaillés :
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 📚 Ressources et Références

### Datasets Utilisés
- **FER2013** : Dataset de reconnaissance d'émotions faciales
- **ElderlyEmotionDataset** : Dataset spécialisé pour les personnes âgées

### Articles et Publications
- MobileNetV2: Inverted Residuals and Linear Bottlenecks
- Deep Learning for Facial Emotion Recognition

### Outils et Bibliothèques
- **TensorFlow** : Framework de deep learning
- **Streamlit** : Interface web
- **OpenCV** : Traitement d'images
- **Scikit-learn** : Métriques et préprocessing


## 📄 Licence

Ce projet est développé dans le cadre d'un stage académique pour la Fondation MASCIR UM6P.

## 📞 Contact

Pour toute question ou suggestion :
- **Étudiant** : Hani El Khalfi
- **Institution** : Fondation MASCIR UM6P

---

**Note** : Ce projet démontre l'application pratique de l'apprentissage profond pour la reconnaissance d'émotions faciales, avec une interface utilisateur moderne et intuitive. 