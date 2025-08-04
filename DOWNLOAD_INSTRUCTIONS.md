# 📥 Instructions de Téléchargement des Fichiers Volumineux

## ⚠️ Fichiers Non Inclus dans le Repository

En raison des limitations de taille de GitHub (100 MB par fichier), les fichiers suivants ne sont pas inclus dans ce repository :

### 🎯 Fichiers Manquants

1. **`final_emotion_recognition_model.h5`** (13 MB)
   - Modèle MobileNetV2 entraîné pour la reconnaissance d'émotions
   - **Nécessaire pour faire fonctionner l'application**

2. **`fer2013.zip`** (67 MB)
   - Dataset FER2013 pour l'entraînement
   - Contient des images d'émotions faciales

3. **`ElderlyEmotionDataset.zip`** (2.0 GB)
   - Dataset spécialisé pour les personnes âgées
   - Utilisé pour l'entraînement avancé

## 🚀 Comment Obtenir Ces Fichiers

### Option 1 : Contact Direct
Contactez l'étudiant ou l'encadrant pour obtenir ces fichiers via :
- Google Drive
- Dropbox
- WeTransfer
- Clé USB

### Option 2 : Téléchargement des Datasets
- **FER2013** : Disponible sur [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)
- **ElderlyEmotionDataset** : Contactez l'équipe de recherche

### Option 3 : Entraînement du Modèle
Utilisez le script `entraînement du modèle.py` pour :
1. Télécharger les datasets
2. Entraîner le modèle
3. Générer `final_emotion_recognition_model.h5`

## 📁 Structure Attendue

Après avoir obtenu les fichiers, placez-les dans le répertoire racine :

```
app/
├── app.py                              # ✅ Inclus
├── README.md                           # ✅ Inclus
├── requirements.txt                    # ✅ Inclus
├── model_metadata.json                 # ✅ Inclus
├── entraînement du modèle.py           # ✅ Inclus
├── final_emotion_recognition_model.h5  # ❌ À télécharger
├── fer2013.zip                         # ❌ À télécharger
└── ElderlyEmotionDataset.zip           # ❌ À télécharger
```

## 🎯 Démarrage Rapide

1. **Téléchargez les fichiers manquants**
2. **Installez les dépendances** :
   ```bash
   pip install -r requirements.txt
   ```
3. **Lancez l'application** :
   ```bash
   streamlit run app.py
   ```

## 📞 Contact

Pour obtenir les fichiers volumineux :
- **Étudiant** : [Votre nom]
- **Encadrant** : [Nom de l'encadrant]
- **Email** : [Votre email]

---

**Note** : L'application ne fonctionnera pas sans le fichier `final_emotion_recognition_model.h5` ! 