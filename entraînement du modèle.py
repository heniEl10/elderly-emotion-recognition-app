import os
import cv2
import numpy as np
from deepface import DeepFace
from shutil import move # Importe la fonction move pour déplacer les fichiers

# --- Configuration ---
# Chemin vers votre dataset
DATASET_PATH = '/content/drive/MyDrive/ElderlyEmotionDataset'

# Seuil de confiance pour le déplacement (70%)
CONFIDENCE_THRESHOLD = 70.0

# Backend de détection pour DeepFace (RetinaFace est souvent plus robuste pour les visages variés)
DEFAULT_DETECTOR_BACKEND = 'retinaface' # Recommandé pour la robustesse

# Labels d'émotions attendus dans votre dataset
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# --- Fonctions ---

def process_and_relabel_dataset(dataset_root_path, confidence_threshold, detector_backend):
    """
    Parcourt le dataset, analyse les émotions dans chaque image,
    et déplace les images vers le dossier d'émotion correcte si la confiance est > au seuil.
    """
    total_images_processed = 0
    total_faces_detected = 0
    images_relabelled = 0
    images_skipped = 0

    print(f"Démarrage de l'analyse du dataset : {dataset_root_path}")
    print(f"Seuil de confiance pour le déplacement : {confidence_threshold}%")
    print(f"Backend de détection utilisé : {detector_backend}")

    for current_label in EMOTION_LABELS:
        current_folder_path = os.path.join(dataset_root_path, current_label)

        if not os.path.exists(current_folder_path):
            print(f"AVERTISSEMENT : Le dossier {current_folder_path} n'existe pas. Ignoré.")
            continue

        print(f"\n--- Traitement du dossier : {current_label} ---")

        for img_name in os.listdir(current_folder_path):
            img_path = os.path.join(current_folder_path, img_name)

            if not os.path.isfile(img_path): # Skip directories or other files
                continue

            # Check if it's an image file
            if not (img_name.lower().endswith(('.png', '.jpg', '.jpeg'))):
                print(f"Ignoré (non-image) : {img_path}")
                images_skipped += 1
                continue

            try:
                img = cv2.imread(img_path)
                if img is None:
                    print(f"Erreur de lecture de l'image : {img_path}. Ignoré.")
                    images_skipped += 1
                    continue

                total_images_processed += 1

                # Analyse DeepFace
                # enforce_detection=True pour s'assurer qu'une face est détectée pour l'analyse
                analysis_results = DeepFace.analyze(
                    img_path=img,
                    actions=['emotion'],
                    enforce_detection=True, # Important: force détection ou lève une erreur
                    detector_backend=detector_backend
                )

                # On suppose qu'il y a une seule face dominante par image pour l'étiquetage
                if len(analysis_results) > 0:
                    total_faces_detected += 1
                    dominant_emotion_result = analysis_results[0]['dominant_emotion']
                    emotion_scores = analysis_results[0]['emotion']

                    dominant_emotion_probability = emotion_scores[dominant_emotion_result]

                    print(f"  Analysé : {img_name} (Actuel: {current_label}) -> Détecté: {dominant_emotion_result} ({dominant_emotion_probability:.2f}%)")

                    # Vérifier le seuil de confiance et le déplacement
                    if dominant_emotion_probability >= confidence_threshold and dominant_emotion_result != current_label:

                        target_folder_path = os.path.join(dataset_root_path, dominant_emotion_result)

                        # Créer le dossier cible si il n'existe pas
                        os.makedirs(target_folder_path, exist_ok=True)

                        new_img_path = os.path.join(target_folder_path, img_name)

                        # Déplacer l'image
                        move(img_path, new_img_path)
                        images_relabelled += 1
                        print(f"    DÉPLACÉ : '{img_name}' de '{current_label}' vers '{dominant_emotion_result}'")
                    elif dominant_emotion_probability < confidence_threshold:
                        print(f"    Non déplacé : Confiance ({dominant_emotion_probability:.2f}%) inférieure au seuil de {confidence_threshold}%.")
                    else: # dominant_emotion_result == current_label and confidence >= threshold
                        print(f"    Correctement étiqueté et confiance suffisante. Pas de déplacement nécessaire.")

                else:
                    print(f"  AVERTISSEMENT : Aucune face détectée dans : {img_path}. Ignoré pour le réétiquetage.")
                    images_skipped += 1 # Compter comme sauté si aucune face

            except ValueError as e:
                # DeepFace lève ValueError si enforce_detection=True et pas de face
                print(f"  Erreur d'analyse (pas de face détectée ou problème) pour {img_path}: {e}. Ignoré.")
                images_skipped += 1
            except Exception as e:
                print(f"  Erreur inattendue pour {img_path}: {e}. Ignoré.")
                images_skipped += 1

    print("\n--- Rapport Final ---")
    print(f"Images totales scannées : {total_images_processed}")
    print(f"Faces détectées avec succès : {total_faces_detected}")
    print(f"Images réétiquetées (déplacées) : {images_relabelled}")
    print(f"Images ignorées (erreur/pas de face/non-image) : {images_skipped}")
    print("\nProcessus terminé.")

# 2. Exécuter la fonction de réétiquetage
process_and_relabel_dataset(DATASET_PATH, CONFIDENCE_THRESHOLD, DEFAULT_DETECTOR_BACKEND)

# Cellule 1 : Installation des dépendances
!pip install tensorflow keras deepface opencv-python numpy pandas matplotlib scikit-learn
# tf-keras est nécessaire pour TensorFlow 2.16+
!pip install tf-keras

# Cellule 2 : Importations et Montage de Google Drive

import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from deepface import DeepFace
from tqdm.notebook import tqdm # Pour les barres de progression dans Colab

# --- Configuration des chemins ---
FER2013_PATH = '/content/drive/MyDrive/fer2013/fer2013.csv' # Assurez-vous que le CSV est bien là
ELDERLY_DATASET_PATH = '/content/drive/MyDrive/ElderlyEmotionDataset'

# --- Paramètres du modèle et de l'entraînement ---
IMG_SIZE = (48, 48) # Taille d'entrée du modèle comme spécifié
INPUT_SHAPE = (IMG_SIZE[0], IMG_SIZE[1], 3) # MobileNetV2 attend 3 canaux (RGB)
NUM_CLASSES = 7 # angry, disgust, fear, happy, sad, surprise, neutral

BATCH_SIZE = 32
EPOCHS_PHASE1 = 20 # Époques pour le pré-entraînement
EPOCHS_PHASE2 = 30 # Époques pour le fine-tuning

# Noms des émotions (doivent correspondre à l'ordre de vos labels si l'encodage est numérique)
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# --- Configuration du détecteur DeepFace (pour l'étape 2) ---
DEEPFACE_DETECTOR_BACKEND = 'retinaface' # RetinaFace est bon pour la robustesse

# Cellule 3 : Étape 1 : Pré-entraînement sur FER-2013

print("\n--- Étape 1 : Pré-entraînement sur FER-2013 ---")

# 1. Chargement de FER-2013
print("Chargement de la base de données FER-2013...")
try:
    data = pd.read_csv(FER2013_PATH)
except FileNotFoundError:
    print(f"Erreur: Le fichier FER-2013 n'a pas été trouvé à l'emplacement: {FER2013_PATH}")
    print("Veuillez vérifier le chemin ou télécharger le dataset (ex: depuis Kaggle) et le placer correctement.")
    # Exit or raise error, cannot proceed without FER2013
    raise

# Convertir les pixels en numpy array et les labels
pixels = data['pixels'].tolist()
faces = []
for pixel_sequence in tqdm(pixels, desc="Traitement pixels FER-2013"):
    face = [int(p) for p in pixel_sequence.split(' ')]
    face = np.asarray(face).reshape(48, 48)
    face = cv2.resize(face.astype('uint8'), IMG_SIZE) # Redimensionner à 48x48
    face = np.stack([face, face, face], axis=-1) # Convertir en 3 canaux (RGB) pour MobileNetV2
    faces.append(face.astype('float32')) # S'assurer que le type est float32

faces = np.asarray(faces)
emotions = data['emotion'].values

# Normalisation
faces = faces / 255.0

# Division du dataset (train/validation/test)
X_train_fer, X_temp_fer, y_train_fer, y_temp_fer = train_test_split(faces, emotions, test_size=0.2, random_state=42, stratify=emotions)
X_val_fer, X_test_fer, y_val_fer, y_test_fer = train_test_split(X_temp_fer, y_temp_fer, test_size=0.5, random_state=42, stratify=y_temp_fer)

print(f"FER-2013 - Images d'entraînement: {len(X_train_fer)}")
print(f"FER-2013 - Images de validation: {len(X_val_fer)}")
print(f"FER-2013 - Images de test: {len(X_test_fer)}")

# 2. Data Augmentation pour FER-2013
print("Configuration de l'augmentation de données pour FER-2013...")
datagen_fer = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)
datagen_fer.fit(X_train_fer)

# 3. Construction du modèle MobileNetV2 personnalisé
print("Construction du modèle MobileNetV2 pour le pré-entraînement...")
base_model = MobileNetV2(input_shape=INPUT_SHAPE, include_top=False, weights='imagenet')

# Ajoutez vos propres couches de classification
x = base_model.output
x = GlobalAveragePooling2D()(x) # Réduit les dimensions spatiales
x = Dense(256, activation='relu')(x) # Couche Dense pour la classification
predictions = Dense(NUM_CLASSES, activation='softmax', name='predictions')(x)

model_phase1 = Model(inputs=base_model.input, outputs=predictions)

# Compilez le modèle
model_phase1.compile(optimizer=Adam(learning_rate=0.001),
                     loss='sparse_categorical_crossentropy', # Utilisation de sparse_categorical_crossentropy
                     metrics=['accuracy'])

# 4. Entraînement sur FER-2013
print(f"Entraînement de MobileNetV2 sur FER-2013 pour {EPOCHS_PHASE1} époques...")

# Callbacks
checkpoint_fer = ModelCheckpoint(
    'best_model_fer2013.h5', # Sauvegarde les meilleurs poids ici
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)
early_stopping_fer = EarlyStopping(
    monitor='val_accuracy',
    patience=5, # Arrête l'entraînement si val_accuracy ne s'améliore pas après 5 époques
    mode='max',
    verbose=1
)

history_phase1 = model_phase1.fit(
    datagen_fer.flow(X_train_fer, y_train_fer, batch_size=BATCH_SIZE),
    validation_data=(X_val_fer, y_val_fer),
    epochs=EPOCHS_PHASE1,
    callbacks=[checkpoint_fer, early_stopping_fer],
    verbose=1
)

print("\nPré-entraînement sur FER-2013 terminé.")
# Chargez les meilleurs poids pour l'évaluation ou la prochaine étape
model_phase1.load_weights('best_model_fer2013.h5')

# Évaluation sur le jeu de test de FER-2013
print("\nÉvaluation du modèle pré-entraîné sur le jeu de test FER-2013:")
loss_fer, acc_fer = model_phase1.evaluate(X_test_fer, y_test_fer, verbose=0)
print(f"Précision sur le test FER-2013: {acc_fer*100:.2f}%")

# Cellule 4 : Étape 2 : Adaptation à l'application en temps réel avec transfert de connaissances

print("\n--- Étape 2 : Adaptation au dataset ElderlyEmotionDataset ---")

# 1. Chargement et prétraitement de ElderlyEmotionDataset
print("Chargement et détection de visages dans ElderlyEmotionDataset...")

X_elderly, y_elderly = [], []
image_names_elderly = [] # Pour garder une trace des noms de fichiers
skipped_elderly_images = 0

for label_idx, label_name in enumerate(EMOTION_LABELS):
    folder_path = os.path.join(ELDERLY_DATASET_PATH, label_name)
    if not os.path.exists(folder_path):
        print(f"AVERTISSEMENT: Le dossier {folder_path} n'existe pas. Ignoré.")
        continue

    print(f"Traitement du dossier: {label_name}")
    for img_name in tqdm(os.listdir(folder_path), desc=f"Détection visages dans {label_name}"):
        img_path = os.path.join(folder_path, img_name)

        if not os.path.isfile(img_path):
            continue
        if not (img_name.lower().endswith(('.png', '.jpg', '.jpeg'))):
            skipped_elderly_images += 1
            continue

        try:
            img = cv2.imread(img_path)
            if img is None:
                skipped_elderly_images += 1
                continue

            # DeepFace pour la détection de visages
            # Important: enforce_detection=False pour ne pas planter si pas de visage
            faces_detected = DeepFace.extract_faces(
                img_path=img,
                detector_backend=DEEPFACE_DETECTOR_BACKEND,
                enforce_detection=False,
                align=True # Alignement automatique par DeepFace
            )

            if faces_detected and len(faces_detected) > 0:
                # Prenez le premier visage détecté (si plusieurs, on prend le plus grand par défaut)
                # DeepFace.extract_faces retourne déjà des visages recadrés et alignés
                face_image_data = faces_detected[0]
                face_array = face_image_data['face'] # C'est déjà un numpy array RGB

                # Redimensionner à IMG_SIZE et s'assurer 3 canaux
                face_array_resized = cv2.resize(face_array, IMG_SIZE)
                if face_array_resized.shape[-1] == 1: # Si c'est en niveaux de gris après redimensionnement
                    face_array_resized = np.stack([face_array_resized]*3, axis=-1) # Convertir en 3 canaux

                X_elderly.append(face_array_resized / 255.0) # Normalisation
                y_elderly.append(label_idx)
                image_names_elderly.append(img_name) # Garde le nom de l'image
            else:
                skipped_elderly_images += 1
        except Exception as e:
            print(f"Erreur lors du traitement de {img_path}: {e}. Ignoré.")
            skipped_elderly_images += 1

X_elderly = np.asarray(X_elderly)
y_elderly = np.asarray(y_elderly)

print(f"ElderlyEmotionDataset - Visages détectés et prétraités: {len(X_elderly)}")
print(f"ElderlyEmotionDataset - Images ignorées: {skipped_elderly_images}")

if len(X_elderly) == 0:
    print("Aucun visage détecté dans ElderlyEmotionDataset. Fin du processus.")
    # Optionnel: sys.exit() ou raise une erreur
    exit()

# 2. Fusion des données (ElderlyEmotionDataset + FER-2013)
print("Fusion des datasets ElderlyEmotionDataset et FER-2013...")
# Pour la fusion, utilisons les données d'entraînement et de validation de FER-2013
# ou un sous-ensemble si FER-2013 est trop grand par rapport à ElderlyEmotionDataset.
# Ici, nous fusionnons tout X_train_fer, X_val_fer et X_elderly.

X_merged = np.concatenate((X_train_fer, X_val_fer, X_elderly), axis=0)
y_merged = np.concatenate((y_train_fer, y_val_fer, y_elderly), axis=0)

# Re-diviser le dataset fusionné pour l'entraînement et la validation du fine-tuning
X_train_merged, X_test_merged, y_train_merged, y_test_merged = train_test_split(
    X_merged, y_merged, test_size=0.2, random_state=42, stratify=y_merged
)
# Note: Nous utilisons un seul split test ici pour la validation finale du modèle fine-tuné.
# Vous pouvez ajouter un jeu de validation séparé si vous le souhaitez.

print(f"Dataset fusionné - Images d'entraînement: {len(X_train_merged)}")
print(f"Dataset fusionné - Images de test: {len(X_test_merged)}")

# 3. Data Augmentation pour le dataset fusionné
print("Configuration de l'augmentation de données pour le dataset fusionné...")
datagen_merged = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode='nearest'
)
datagen_merged.fit(X_train_merged)

# 4. MobileNetV2 avec Transfer Learning (Fine-tuning)
print("Préparation du modèle MobileNetV2 pour le fine-tuning...")
# Rechargez la structure du modèle et chargez les poids pré-entraînés sur FER-2013
base_model_finetune = MobileNetV2(input_shape=INPUT_SHAPE, include_top=False, weights='imagenet')

# Assurez-vous que la tête de classification est la même
x = base_model_finetune.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
predictions = Dense(NUM_CLASSES, activation='softmax', name='predictions')(x)

model_finetune = Model(inputs=base_model_finetune.input, outputs=predictions)

# Charger les poids du modèle pré-entraîné sur FER-2013
model_finetune.load_weights('best_model_fer2013.h5')

# Stratégie de Fine-tuning: D'abord, geler toutes les couches du modèle de base
for layer in base_model_finetune.layers:
    layer.trainable = False

# Compiler le modèle pour l'entraînement de la tête de classification
model_finetune.compile(optimizer=Adam(learning_rate=0.001),
                       loss='sparse_categorical_crossentropy',
                       metrics=['accuracy'])

print("Entraînement initial de la tête de classification...")
# Entraînement initial de la tête de classification (couches supérieures non-gelées)
history_finetune_head = model_finetune.fit(
    datagen_merged.flow(X_train_merged, y_train_merged, batch_size=BATCH_SIZE),
    validation_data=(X_test_merged, y_test_merged), # Utilisation du jeu de test comme validation temporaire
    epochs=5, # Quelques époques pour la tête de classification
    verbose=1
)

# Phase de dégel (unfreezing) et fine-tuning de l'ensemble du modèle
print("\nDégel des couches et fine-tuning de l'ensemble du modèle...")
# Dégeler les dernières couches du modèle de base (ou toutes)
for layer in base_model_finetune.layers[-50:]: # Exemple: dégel des 50 dernières couches
    layer.trainable = True
for layer in base_model_finetune.layers[:-50]: # Geler les autres couches
    layer.trainable = False

# Recompiler avec un taux d'apprentissage plus faible pour le fine-tuning
model_finetune.compile(optimizer=Adam(learning_rate=0.0001), # Taux d'apprentissage plus faible
                       loss='sparse_categorical_crossentropy',
                       metrics=['accuracy'])

# Callbacks pour le fine-tuning
checkpoint_finetune = ModelCheckpoint(
    'best_final_emotion_model.h5', # Sauvegarde le modèle final ici
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)
early_stopping_finetune = EarlyStopping(
    monitor='val_accuracy',
    patience=10, # Plus de patience pour le fine-tuning
    mode='max',
    verbose=1
)

history_phase2 = model_finetune.fit(
    datagen_merged.flow(X_train_merged, y_train_merged, batch_size=BATCH_SIZE),
    validation_data=(X_test_merged, y_test_merged),
    epochs=EPOCHS_PHASE2,
    callbacks=[checkpoint_finetune, early_stopping_finetune],
    verbose=1
)

print("\nFine-tuning du modèle terminé.")

# --- Évaluation Finale du Modèle ---
print("\n--- Évaluation Finale du Modèle ---")
model_final = Model(inputs=base_model_finetune.input, outputs=predictions) # Recréer le modèle pour s'assurer des bonnes couches
model_final.load_weights('best_final_emotion_model.h5') # Charger les meilleurs poids finaux

# Évaluation sur le jeu de test final
loss_final, acc_final = model_final.evaluate(X_test_merged, y_test_merged, verbose=0)
print(f"Précision finale sur le jeu de test combiné: {acc_final*100:.2f}%")

# Rapport de classification
print("\nRapport de Classification :")
y_pred_probs = model_final.predict(X_test_merged)
y_pred_labels = np.argmax(y_pred_probs, axis=1)
print(classification_report(y_test_merged, y_pred_labels, target_names=EMOTION_LABELS))

# Matrice de confusion
cm = confusion_matrix(y_test_merged, y_pred_labels)
plt.figure(figsize=(10, 8))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Matrice de Confusion')
plt.colorbar()
tick_marks = np.arange(len(EMOTION_LABELS))
plt.xticks(tick_marks, EMOTION_LABELS, rotation=45)
plt.yticks(tick_marks, EMOTION_LABELS)
plt.tight_layout()
plt.ylabel('Vraie Étiquette')
plt.xlabel('Étiquette Prédite')
plt.show()

print("\nProcessus d'entraînement complet terminé. Le modèle final est sauvegardé sous 'best_final_emotion_model.h5'.")

"""# Transfer learning"""

# --- Cellule 1: Installation des Dépendances & Montage de Google Drive ---
!pip install deepface opencv-python tensorflow scikit-learn matplotlib
# Assurez-vous que tf-keras est installé si votre version de TensorFlow le requiert
!pip install tf-keras

print("Installation terminée.")

# Importations principales pour les cellules suivantes
import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Flatten, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from deepface import DeepFace
import matplotlib.pyplot as plt

print("\nImportations des modules terminées.")

# --- Cellule 2: Configuration & Variables Globales ---

# Définition des chemins des datasets
FER2013_PATH = '/content/drive/MyDrive/fer2013'
ELDERLY_DATASET_PATH = '/content/drive/MyDrive/ElderlyEmotionDataset'

# Chemin pour sauvegarder les modèles et les journaux sur Google Drive
OUTPUT_MODELS_DIR = '/content/drive/MyDrive/EmotionRecognition_Models'

# Création du dossier de sortie sur Google Drive si il n'existe pas
os.makedirs(OUTPUT_MODELS_DIR, exist_ok=True)
print(f"Les modèles seront sauvegardés dans : {OUTPUT_MODELS_DIR}")

# Vérification de l'existence des chemins des datasets
if not os.path.exists(FER2013_PATH):
    print(f"AVERTISSEMENT: Le chemin FER2013_PATH ({FER2013_PATH}) n'existe pas. Assurez-vous que le dataset est bien là.")
    print("Pour télécharger FER-2013, vous pouvez utiliser Kaggle API:")
    print("  1. Téléchargez kaggle.json depuis votre compte Kaggle.")
    print("  2. Uploadez-le ici (colab.research.google.com/files).")
    print("  3. Exécutez: !mkdir ~/.kaggle && !cp kaggle.json ~/.kaggle/ && !chmod 600 ~/.kaggle/kaggle.json")
    print("  4. Exécutez: !kaggle datasets download -d msambare/fer2013 && !unzip fer2013.zip -d {FER2013_PATH}")
    # Ne pas sortir ici pour permettre à l'utilisateur de corriger, mais l'entraînement échouera si les données sont absentes.
    # exit()

if not os.path.exists(ELDERLY_DATASET_PATH):
    print(f"AVERTISSEMENT: Le chemin ELDERLY_DATASET_PATH ({ELDERLY_DATASET_PATH}) n'existe pas. Assurez-vous que le dataset est bien là.")
    # exit()

# Paramètres du modèle
IMG_SIZE = (96, 96) # Taille d'entrée pour MobileNetV2. Garder 96x96 pour équilibre performance/détail.
BATCH_SIZE = 32
EPOCHS_PHASE1 = 20 # Nombre d'époques pour le pré-entraînement
EPOCHS_PHASE2 = 30 # Nombre d'époques pour le fine-tuning
NUM_CLASSES = 7 # angry, disgust, fear, happy, neutral, sad, surprise

# Labels d'émotion (doivent correspondre aux noms des dossiers)
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Encoder les labels pour One-Hot Encoding
label_encoder = LabelEncoder()
# Fit l'encoder sur tous les labels possibles dès le début
label_encoder.fit(EMOTION_LABELS)
onehot_encoder = OneHotEncoder(sparse_output=False, categories=[range(NUM_CLASSES)])
onehot_encoder.fit(label_encoder.transform(EMOTION_LABELS).reshape(-1, 1))

print("Configuration initiale terminée.")

# --- Cellule 3: Fonctions Utilitaires (Chargement, Modèle, Callbacks) ---

def load_and_preprocess_images(path, is_fer2013=False, use_deepface_detector=False):
    """
    Charge les images depuis un chemin donné, les redimensionne, convertit en RGB,
    et normalise les pixels. Utilise DeepFace pour la détection si spécifié.
    Retourne les labels sous forme d'entiers (non-one-hot encodés).
    """
    images = []
    labels = [] # Sera la liste des noms d'émotions (strings)
    skipped_images_count = 0
    detected_faces_count = 0 # Compteur pour les visages détectés

    print(f"\nChargement et prétraitement depuis : {path}")

    # Cette fonction est maintenant plus robuste pour gérer les sous-dossiers directement ou les dossiers train/test
    # Cible les sous-dossiers d'émotion
    emotion_subdirs = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)) and d in EMOTION_LABELS]

    if not emotion_subdirs and is_fer2013: # C'est le cas pour FER2013 qui a /train/emotion et /test/emotion
        all_sub_images = []
        all_sub_labels = [] # Collecte les noms d'émotions bruts
        for sub_folder in ['train', 'test']:
            sub_path = os.path.join(path, sub_folder)
            if os.path.exists(sub_path):
                # Appel récursif, mais on ne veut pas l'encodage ici pour stratify
                # Donc, on va collecter les images et les labels bruts
                sub_images, sub_raw_labels = load_and_preprocess_images(sub_path, is_fer2013=False, use_deepface_detector=False)
                all_sub_images.extend(sub_images)
                all_sub_labels.extend(sub_raw_labels) # Stocke les labels bruts ici
            else:
                print(f"  AVERTISSEMENT: Sous-dossier '{sub_folder}' manquant dans {path}.")

        if not all_sub_images:
            return np.array([]), np.array([])

        images_np = np.array(all_sub_images).astype('float32') / 255.0
        return images_np, np.array(all_sub_labels)


    for emotion_label in emotion_subdirs:
        emotion_folder_path = os.path.join(path, emotion_label)
        print(f"  Traitement des images de {emotion_label} dans {emotion_folder_path}...")

        for img_name in os.listdir(emotion_folder_path):
            img_path = os.path.join(emotion_folder_path, img_name)
            if not os.path.isfile(img_path): continue
            if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')): continue

            try:
                img = cv2.imread(img_path)
                if img is None:
                    skipped_images_count += 1
                    # print(f"    AVERTISSEMENT: Impossible de lire l'image : {img_name}. Format invalide ou corrompu.")
                    continue

                if len(img.shape) == 2: # Niveaux de gris
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                elif img.shape[2] == 4: # RGBA
                    img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

                if use_deepface_detector:
                    try:
                        detected_faces = DeepFace.extract_faces(
                            img_path=img,
                            detector_backend='opencv',
                            enforce_detection=True
                        )

                        if len(detected_faces) > 0:
                            face_area = detected_faces[0]['facial_area']
                            x, y, w, h = face_area['x'], face_area['y'], face_area['w'], face_area['h']
                            face_crop = img[y:y+h, x:x+w]
                            face_crop_resized = cv2.resize(face_crop, IMG_SIZE)
                            images.append(face_crop_resized)
                            labels.append(emotion_label) # Conserve le label sous forme de string
                            detected_faces_count += 1
                        else:
                            skipped_images_count += 1
                            # Cette branche ne devrait pas être atteinte avec enforce_detection=True,
                            # car DeepFace lèverait une ValueError avant.
                            # Gardé ici par précaution si enforce_detection=False était utilisé temporairement.
                            # print(f"    DEBUG: Aucune face détectée (malgré enforce_detection=True) : {img_name}.")
                    except ValueError as ve:
                        # DeepFace lève ValueError si enforce_detection=True et pas de face détectée
                        skipped_images_count += 1
                        # print(f"    AVERTISSEMENT: Face non détectée dans {img_name}. Ignoré. Erreur: {ve}")
                        continue
                    except Exception as de: # Autres erreurs de détection DeepFace
                        skipped_images_count += 1
                        # print(f"    AVERTISSEMENT: Erreur DeepFace inattendue pour {img_name}: {de}. Ignoré.")
                        continue
                else:
                    img_resized = cv2.resize(img, IMG_SIZE)
                    images.append(img_resized)
                    labels.append(emotion_label)

            except Exception as e:
                skipped_images_count += 1
                # print(f"    AVERTISSEMENT: Erreur de prétraitement générique pour {img_name}: {e}. Ignoré.")
                continue

    print(f"  Total d'images chargées pour cette étape : {len(images)}. Visages détectés et chargés : {detected_faces_count}. Images ignorées : {skipped_images_count}")

    if not images:
        return np.array([]), np.array([])

    images_np = np.array(images).astype('float32') / 255.0

    return images_np, np.array(labels) # Retourne les labels sous forme de np.array de strings



def build_mobilenet_model(input_shape, num_classes, fine_tune_from_layer=None):
    base_model = MobileNetV2(input_shape=input_shape,
                             include_top=False,
                             weights='imagenet')

    if fine_tune_from_layer is not None:
        base_model.trainable = True
        set_trainable = False
        for layer in base_model.layers:
            if layer.name == fine_tune_from_layer:
                set_trainable = True
            if not set_trainable:
                layer.trainable = False
        print(f"Couches de MobileNetV2 figées jusqu'à '{fine_tune_from_layer}'.")
    else:
        base_model.trainable = True
        print("MobileNetV2 est complètement entraînable.")

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    return model

def get_callbacks(model_name_prefix, learning_rate):
    checkpoint_filepath = os.path.join(OUTPUT_MODELS_DIR, f'{model_name_prefix}_best_model.h5')
    checkpoint = ModelCheckpoint(
        filepath=checkpoint_filepath, # Utilise 'filepath' au lieu de 'checkpoint_filepath'
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=8,
        restore_best_weights=True
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=4,
        min_lr=1e-7,
        verbose=1
    )
    return [checkpoint, early_stopping, reduce_lr]

print("Fonctions utilitaires définies.")

# --- Cellule 4: ÉTAPE 1 : Pré-entraînement sur FER-2013 ---

import json # Import the json module

print("\n### DÉBUT DE L'ÉTAPE 1: Pré-entraînement sur FER-2013 ###")

# Chargement et prétraitement de FER-2013
# X_fer_combined contiendra les images normalisées
# y_fer_combined contiendra les noms d'émotions (strings)
X_fer_combined, y_fer_combined_raw = load_and_preprocess_images(FER2013_PATH, is_fer2013=True, use_deepface_detector=False)

# Vérifier si des données ont été chargées
if X_fer_combined.size == 0:
    print("Aucune image n'a été chargée pour FER-2013. Veuillez vérifier le chemin et le contenu du dataset.")
else:
    # Convertir les labels string en entiers pour stratify
    y_fer_combined_int = label_encoder.transform(y_fer_combined_raw)

    # Diviser le dataset combiné FER-2013 en TRAIN et TEST
    # Utiliser stratify avec les labels entiers
    X_fer_train, X_fer_test, y_fer_train_int, y_fer_test_int = train_test_split(
        X_fer_combined, y_fer_combined_int, test_size=0.2, random_state=42, stratify=y_fer_combined_int
    )

    # Convertir les labels entiers en One-Hot Encoding APRÈS le split
    y_fer_train = onehot_encoder.transform(y_fer_train_int.reshape(-1, 1))
    y_fer_test = onehot_encoder.transform(y_fer_test_int.reshape(-1, 1))

    print(f"FER-2013 Entraînement: {X_fer_train.shape}, Test: {X_fer_test.shape}")

    # Augmentation de données pour FER-2013 (pour le jeu d'entraînement)
    train_datagen_fer = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    train_generator_fer = train_datagen_fer.flow(X_fer_train, y_fer_train, batch_size=BATCH_SIZE)

    # Construction du modèle pour la Phase 1 (tout entraînable pour le pré-entraînement)
    model_phase1 = build_mobilenet_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), num_classes=NUM_CLASSES, fine_tune_from_layer=None)
    model_phase1.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    print("\nRésumé du modèle pour la Phase 1:")
    model_phase1.summary()

    # Phase 1 Training
    print("\nDébut de l'entraînement de la Phase 1 (Pré-entraînement sur FER-2013)...")
    history_phase1 = model_phase1.fit(
        train_generator_fer,
        steps_per_epoch=len(X_fer_train) // BATCH_SIZE,
        epochs=EPOCHS_PHASE1,
        validation_data=(X_fer_test, y_fer_test),
        callbacks=get_callbacks('model_fer_pretrained', 0.001) # Sauvegarde le meilleur modèle dans OUTPUT_MODELS_DIR
    )

    # --- NOUVEAU: Sauvegarde de l'historique de la Phase 1 ---
    history_phase1_path = os.path.join(OUTPUT_MODELS_DIR, 'history_phase1.json')
    with open(history_phase1_path, 'w') as f:
        json.dump(history_phase1.history, f)
    print(f"Historique de la Phase 1 sauvegardé sous : {history_phase1_path}")
    # --- FIN NOUVEAU ---

    print("\n### FIN DE L'ÉTAPE 1 ###")
    print(f"Le meilleur modèle pré-entraîné sur FER-2013 est sauvegardé dans : {os.path.join(OUTPUT_MODELS_DIR, 'model_fer_pretrained_best_model.h5')}")

# --- Cellule 5: ÉTAPE 2 : Adaptation (Fine-tuning) ---

print("\n### DÉBUT DE L'ÉTAPE 2: Adaptation avec transfert de connaissances (Fine-tuning) ###")

# Chargement et prétraitement de ElderlyEmotionDataset (avec détection de visage DeepFace)
# ATTENTION: Assurez-vous que l'option use_deepface_detector correspond à ce que vous avez utilisé pendant l'entraînement.
# (J'utilise False ici pour éviter les erreurs de détection qui ont pu survenir si vous avez eu des problèmes avec True)
X_elderly, y_elderly_raw = load_and_preprocess_images(ELDERLY_DATASET_PATH, is_fer2013=False, use_deepface_detector=False)

if X_elderly.size == 0:
    print("AVERTISSEMENT: Aucune image n'a été chargée pour ElderlyEmotionDataset. La phase de fine-tuning ne pourra pas se dérouler correctement ou sera basée uniquement sur FER-2013.")
    # Si ElderlyEmotionDataset est vide, nous devons ajuster X_merged et y_merged pour qu'ils soient basés uniquement sur FER-2013
    X_merged = X_fer_train # Utiliser uniquement X_fer_train si X_elderly est vide
    y_merged = y_fer_train # Utiliser uniquement y_fer_train si y_elderly est vide
else:
    # Convertir les labels string de Elderly en entiers pour la stratification
    y_elderly_int = label_encoder.transform(y_elderly_raw)

    print(f"ElderlyEmotionDataset images chargées: {X_elderly.shape}")
    # Fusion des données pour le Fine-tuning
    # Nous fusionnons le jeu d'entraînement FER-2013 avec ElderlyEmotionDataset.
    # Cela permet au modèle de conserver les connaissances de FER-2013 et d'apprendre les spécificités de Elderly.
    X_merged = np.concatenate((X_fer_train, X_elderly), axis=0)
    y_merged_int = np.concatenate((y_fer_train_int, y_elderly_int), axis=0) # Concaténer les labels entiers

print(f"Dataset fusionné (FER-2013 TRAIN + Elderly): {X_merged.shape}")

# Division du dataset fusionné en TRAIN, VALIDATION et TEST FINAL
# Utiliser stratify pour maintenir la proportion des classes
# Nous utilisons y_merged_int pour stratify, puis onhot_encoder pour les y_final_*
X_final_train, X_temp, y_final_train_int, y_temp_int = train_test_split(
    X_merged, y_merged_int, test_size=0.2, random_state=42, stratify=y_merged_int
)
X_final_val, X_final_test, y_final_val_int, y_final_test_int = train_test_split(
    X_temp, y_temp_int, test_size=0.5, random_state=42, stratify=y_temp_int
)

# Convertir les labels entiers en One-Hot Encoding APRÈS le split
y_final_train = onehot_encoder.transform(y_final_train_int.reshape(-1, 1))
y_final_val = onehot_encoder.transform(y_final_val_int.reshape(-1, 1))
y_final_test = onehot_encoder.transform(y_final_test_int.reshape(-1, 1))


print(f"Dataset Final - Entraînement: {X_final_train.shape}, Validation: {X_final_val.shape}, Test: {X_final_test.shape}")


# Augmentation de données pour le dataset fusionné (pour le jeu d'entraînement)
train_datagen_merged = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode='nearest'
)
train_generator_merged = train_datagen_merged.flow(X_final_train, y_final_train, batch_size=BATCH_SIZE)


# Construction du modèle pour la Phase 2
# Charge la même architecture MobileNetV2
model_phase2 = build_mobilenet_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), num_classes=NUM_CLASSES, fine_tune_from_layer=None) # Start with all trainable
# Charger les meilleurs poids de la phase 1 (du dossier Drive)
pretrained_weights_path = os.path.join(OUTPUT_MODELS_DIR, 'model_fer_pretrained_best_model.h5')
if os.path.exists(pretrained_weights_path):
    model_phase2.load_weights(pretrained_weights_path)
    print("Poids du modèle pré-entraîné de la Phase 1 chargés avec succès pour la Phase 2.")
else:
    print(f"AVERTISSEMENT: Poids pré-entraînés non trouvés à {pretrained_weights_path}. Le modèle de Phase 2 démarrera avec les poids ImageNet.")

# --- Stratégie de Fine-tuning en deux étapes (A & B) ---

# Étape A: Entraîner uniquement la tête de classification (MobileNetV2 de base figé)
print("\nDébut du fine-tuning (Étape A: Entraînement de la tête seulement)...")
base_model_phase2 = model_phase2.layers[0] # Accéder au modèle de base MobileNetV2
base_model_phase2.trainable = False # Figer la base

model_phase2.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
print("\nRésumé du modèle (Phase 2 - Étape A):")
model_phase2.summary() # Affiche les couches entraînables (seulement la tête)

history_phase2_a = model_phase2.fit(
    train_generator_merged,
    steps_per_epoch=len(X_final_train) // BATCH_SIZE,
    epochs=10, # Quelques époques pour entraîner la tête rapidement
    validation_data=(X_final_val, y_final_val),
    callbacks=get_callbacks('model_merged_phase2_A', 0.001) # Sauvegarde les meilleurs poids de l'Étape A
)

# --- NOUVEAU: Sauvegarde de l'historique de la Phase 2A ---
history_phase2_a_path = os.path.join(OUTPUT_MODELS_DIR, 'history_phase2_a.json')
with open(history_phase2_a_path, 'w') as f:
    json.dump(history_phase2_a.history, f)
print(f"Historique de la Phase 2A sauvegardé sous : {history_phase2_a_path}")
# --- FIN NOUVEAU ---

# Étape B: Dégeler la base (ou une partie) et fine-tuner avec un LR très bas
print("\nDébut du fine-tuning (Étape B: Dégel et entraînement de la base)...")
base_model_phase2.trainable = True # Rendre toute la base entraînable

# Il est souvent préférable de dégeler progressivement. Par exemple, dégeler les dernières couches:
# for layer in base_model_phase2.layers[-30:]: # Dégeler les 30 dernières couches
#     layer.trainable = True

model_phase2.compile(optimizer=Adam(learning_rate=0.00001), # Taux d'apprentissage très faible
                     loss='categorical_crossentropy',
                     metrics=['accuracy'])
print("\nRésumé du modèle (Phase 2 - Étape B):")
model_phase2.summary() # Affiche toutes les couches entraînables

history_phase2_b = model_phase2.fit(
    train_generator_merged,
    steps_per_epoch=len(X_final_train) // BATCH_SIZE,
    epochs=EPOCHS_PHASE2, # Plus d'époques pour le fine-tuning
    validation_data=(X_final_val, y_final_val),
    callbacks=get_callbacks('model_merged_phase2_B', 0.00001) # Sauvegarde les meilleurs poids de l'Étape B
)

# --- NOUVEAU: Sauvegarde de l'historique de la Phase 2B ---
history_phase2_b_path = os.path.join(OUTPUT_MODELS_DIR, 'history_phase2_b.json')
with open(history_phase2_b_path, 'w') as f:
    json.dump(history_phase2_b.history, f)
print(f"Historique de la Phase 2B sauvegardé sous : {history_phase2_b_path}")
# --- FIN NOUVEAU ---

# Sauvegarder le modèle final (le meilleur de la Phase 2 - Étape B)
final_model_path = os.path.join(OUTPUT_MODELS_DIR, 'final_emotion_recognition_model.h5')
model_phase2.save(final_model_path)
print(f"\nModèle final de reconnaissance des émotions sauvegardé sous : {final_model_path}")

print("\n### FIN DE L'ÉTAPE 2 ###")

# --- Cellule 6: Évaluation du Modèle Final et Visualisation ---

# --- 0. Configuration et Importations (Assurez-vous que les Cellules 1, 2, 3 sont déjà exécutées et en mémoire) ---
# RAPPEL IMPORTANT : Pour que ce code fonctionne, vous devez :
# 1. Avoir exécuté les Cellules 1, 2, et 3 de votre script d'entraînement pour définir les variables globales (EMOTION_LABELS, IMG_SIZE, OUTPUT_MODELS_DIR, etc.) et les fonctions (load_and_preprocess_images, build_mobilenet_model).
# 2. Avoir exécuté les Cellules 4 et 5 de votre script d'entraînement (après les modifications pour sauvegarder les historiques) pour que les fichiers .h5 des modèles et les fichiers .json des historiques soient créés sur votre Google Drive.

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from deepface import DeepFace # Nécessaire pour load_and_preprocess_images si use_deepface_detector=True
import matplotlib.pyplot as plt
import seaborn as sns # Pour de meilleures visualisations des matrices de confusion
import json # Pour charger les historiques

# --- 1. Chargement et Préparation des Jeux de Données de Test ---

print("\n--- Chargement des jeux de données de test pour l'évaluation ---")

# Re-initialiser les encodeurs si cette cellule est exécutée dans une nouvelle session Colab
# Ceci est crucial car ils doivent être "fit" sur tous les labels possibles
# Assurez-vous que EMOTION_LABELS, NUM_CLASSES, etc. sont définis globalement
label_encoder = LabelEncoder()
label_encoder.fit(EMOTION_LABELS) # Fit sur tous les labels possibles
onehot_encoder = OneHotEncoder(sparse_output=False, categories=[range(NUM_CLASSES)])
onehot_encoder.fit(label_encoder.transform(EMOTION_LABELS).reshape(-1, 1))

# Chargement de FER-2013 pour le test de Phase 1
# La fonction load_and_preprocess_images retourne y_raw (strings)
X_fer_combined, y_fer_combined_raw = load_and_preprocess_images(FER2013_PATH, is_fer2013=True, use_deepface_detector=False)

if X_fer_combined.size == 0:
    print("ERREUR: Impossible de charger les données FER-2013. Vérifiez le chemin ou le contenu. Les graphiques pour Phase 1 seront incomplets.")
    X_fer_test, y_fer_test_onehot, y_fer_test_int = np.array([]), np.array([]), np.array([])
else:
    y_fer_combined_int = label_encoder.transform(y_fer_combined_raw)
    # Re-diviser le dataset combiné FER-2013 en TRAIN et TEST pour obtenir X_fer_test et y_fer_test_int
    # (Nous n'avons pas besoin de X_fer_train ici, mais c'est pour refaire le split exact de l'entraînement)
    _, X_fer_test, _, y_fer_test_int = train_test_split(
        X_fer_combined, y_fer_combined_int, test_size=0.2, random_state=42, stratify=y_fer_combined_int
    )
    y_fer_test_onehot = onehot_encoder.transform(y_fer_test_int.reshape(-1, 1))
    print(f"FER-2013 Test Data Loaded: {X_fer_test.shape}, {y_fer_test_onehot.shape}")


# Chargement de ElderlyEmotionDataset pour le test de Phase 2
# ATTENTION: Assurez-vous que l'option use_deepface_detector correspond à ce que vous avez utilisé pendant l'entraînement.
# (J'utilise False ici pour éviter les erreurs de détection qui ont pu survenir)
X_elderly_raw, y_elderly_raw = load_and_preprocess_images(ELDERLY_DATASET_PATH, is_fer2013=False, use_deepface_detector=False)

if X_elderly_raw.size == 0:
    print("ERREUR: Impossible de charger les données ElderlyEmotionDataset. Vérifiez le chemin ou le contenu. Les graphiques finaux seront incomplets.")
    X_final_test, y_final_test_onehot, y_final_test_int = np.array([]), np.array([]), np.array([])
else:
    # Recréer le split du dataset fusionné exactement comme dans la cellule 5
    # Assurez-vous d'avoir X_fer_train_for_merge et y_fer_train_int_for_merge
    # Ces variables devraient être disponibles si la Cellule 4 a été exécutée.
    # Si non, vous devrez les recharger ici ou passer X_fer_train_int comme argument.
    # Pour la robustesse, nous allons les re-charger ici.
    # Note: Cela peut dupliquer le travail si la Cellule 4 vient d'être exécutée.
    # Une meilleure approche serait de stocker X_fer_train et y_fer_train_int dans une variable globale ou de les retourner par la fonction.
    # Pour l'instant, on suppose qu'ils sont disponibles en mémoire ou que load_and_preprocess_images pour fer2013 est idempotent.

    # Pour recréer exactement le X_fer_train et y_fer_train_int utilisés dans la fusion
    # on doit relancer la logique de split de la Cellule 4.
    X_fer_train_for_merge, _, y_fer_train_int_for_merge, _ = train_test_split(
        X_fer_combined, y_fer_combined_int, test_size=0.2, random_state=42, stratify=y_fer_combined_int
    )

    X_merged_for_split = np.concatenate((X_fer_train_for_merge, X_elderly_raw), axis=0)
    y_merged_raw_for_split = np.concatenate((y_fer_train_int_for_merge, label_encoder.transform(y_elderly_raw)), axis=0) # Ensure labels are integers

    _, X_temp, _, y_temp_int = train_test_split(
        X_merged_for_split, y_merged_raw_for_split, test_size=0.2, random_state=42, stratify=y_merged_raw_for_split
    )
    _, X_final_test, _, y_final_test_int = train_test_split(
        X_temp, y_temp_int, test_size=0.5, random_state=42, stratify=y_temp_int
    )
    y_final_test_onehot = onehot_encoder.transform(y_final_test_int.reshape(-1, 1))

    print(f"Final Test Data Loaded: {X_final_test.shape}, {y_final_test_onehot.shape}")


# --- 2. Chargement des Objets History et des Modèles ---

print("\n--- Chargement des historiques d'entraînement et des modèles ---")

history_phase1_path = os.path.join(OUTPUT_MODELS_DIR, 'history_phase1.json')
history_phase2_a_path = os.path.join(OUTPUT_MODELS_DIR, 'history_phase2_a.json')
history_phase2_b_path = os.path.join(OUTPUT_MODELS_DIR, 'history_phase2_b.json')

history_phase1_data = None
history_phase2_a_data = None
history_phase2_b_data = None

try:
    with open(history_phase1_path, 'r') as f:
        history_phase1_data = json.load(f)
    print(f"Historique Phase 1 chargé depuis : {history_phase1_path}")
except Exception as e:
    print(f"Erreur lors du chargement de l'historique Phase 1 : {e}. Les courbes de Phase 1 ne pourront pas être générées.")

try:
    with open(history_phase2_a_path, 'r') as f:
        history_phase2_a_data = json.load(f)
    with open(history_phase2_b_path, 'r') as f:
        history_phase2_b_data = json.load(f)
    print(f"Historiques Phase 2A et 2B chargés.")
except Exception as e:
    print(f"Erreur lors du chargement des historiques Phase 2 : {e}. Les courbes de Phase 2 ne pourront pas être générées.")


model_phase1_path = os.path.join(OUTPUT_MODELS_DIR, 'model_fer_pretrained_best_model.h5')
model_phase2_path = os.path.join(OUTPUT_MODELS_DIR, 'final_emotion_recognition_model.h5') # Ou 'model_merged_phase2_B_best_model.h5'

model_phase1_loaded = None
model_phase2_loaded = None

try:
    model_phase1_loaded = load_model(model_phase1_path)
    print(f"Modèle Phase 1 chargé depuis : {model_phase1_path}")
except Exception as e:
    print(f"Erreur lors du chargement du modèle Phase 1 : {e}. Les graphiques pour Phase 1 ne pourront pas être générés.")

try:
    model_phase2_loaded = load_model(model_phase2_path)
    print(f"Modèle Phase 2 chargé depuis : {model_phase2_path}")
except Exception as e:
    print(f"Erreur lors du chargement du modèle Phase 2 : {e}. Les graphiques finaux ne pourront pas être générés.")


# --- 3. Fonctions de Traçage ---

def plot_accuracy_loss_curves(history_data, title_prefix, start_epoch=0):
    """
    Trace les courbes d'accuracy et de perte à partir d'un dictionnaire d'historique.
    Peut combiner plusieurs historiques si fournis dans une liste.
    """
    if not history_data:
        print(f"Pas de données d'historique disponibles pour '{title_prefix}'.")
        return

    # If history_data is a list, combine histories (not used in this specific setup, but useful for general function)
    if isinstance(history_data, list):
        combined_history = {}
        for h_dict in history_data:
            for key, values in h_dict.items():
                combined_history.setdefault(key, []).extend(values)
        history_data = combined_history

    # Check if essential keys exist
    if 'accuracy' not in history_data or 'val_accuracy' not in history_data or \
       'loss' not in history_data or 'val_loss' not in history_data:
        print(f"L'historique pour '{title_prefix}' ne contient pas toutes les clés nécessaires (accuracy, val_accuracy, loss, val_loss).")
        return

    epochs = range(start_epoch, start_epoch + len(history_data['accuracy']))

    plt.figure(figsize=(12, 5))

    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history_data['accuracy'], 'bo-', label='Train Accuracy')
    plt.plot(epochs, history_data['val_accuracy'], 'ro-', label='Validation Accuracy')
    plt.title(f'{title_prefix} - Précision')
    plt.xlabel('Époques')
    plt.ylabel('Précision')
    plt.legend()
    plt.grid(True)

    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history_data['loss'], 'bo-', label='Train Loss')
    plt.plot(epochs, history_data['val_loss'], 'ro-', label='Validation Loss')
    plt.title(f'{title_prefix} - Perte')
    plt.xlabel('Époques')
    plt.ylabel('Perte')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(y_true_int, y_pred_int, classes, title):
    """Trace une matrice de confusion."""
    if y_true_int.size == 0 or y_pred_int.size == 0:
        print(f"Pas de données pour la matrice de confusion '{title}'.")
        return

    cm = confusion_matrix(y_true_int, y_pred_int)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.xlabel('Prédiction')
    plt.ylabel('Vraie Valeur')
    plt.tight_layout()
    plt.show()

def plot_overall_accuracy_comparison(accuracies, labels, title):
    """Trace un graphique à barres comparant les précisions globales."""
    if not accuracies:
        print(f"Pas de données pour le graphique comparatif '{title}'.")
        return

    plt.figure(figsize=(10, 6))
    sns.barplot(x=labels, y=accuracies, palette='viridis')
    plt.title(title)
    plt.xlabel('Modèle/Phase')
    plt.ylabel('Précision (Accuracy)')
    plt.ylim(0, 1) # Ensure Y-axis goes from 0 to 1
    for index, value in enumerate(accuracies):
        plt.text(index, value + 0.02, f'{value:.2%}', color='black', ha='center')
    plt.tight_layout()
    plt.show()

# --- 4. Génération des Graphiques et Matrices ---

# Courbes de Précision et de Perte pour le Pré-entraînement sur FER-2013 (Phase 1)
if history_phase1_data is not None:
    plot_accuracy_loss_curves(history_phase1_data, 'Courbes de Précision et de Perte pour le Pré-entraînement sur FER-2013 (Phase 1)')

# Matrice de Confusion du Modèle Pré-entraîné sur FER-2013 (Phase 1)
if model_phase1_loaded is not None and X_fer_test.size > 0:
    y_pred_phase1_probs = model_phase1_loaded.predict(X_fer_test)
    y_pred_phase1_int = np.argmax(y_pred_phase1_probs, axis=1)
    plot_confusion_matrix(y_fer_test_int, y_pred_phase1_int, EMOTION_LABELS, 'Matrice de Confusion du Modèle Pré-entraîné sur FER-2013 (Phase 1)')

# Courbes de Précision et de Perte pour le Fine-tuning sur le Dataset Fusionné (Phase 2A et 2B)
if history_phase2_a_data is not None and history_phase2_b_data is not None:
    # Combine histories from phase 2A and 2B
    combined_history_phase2 = {}
    for key in history_phase2_a_data.keys():
        combined_history_phase2[key] = history_phase2_a_data[key] + history_phase2_b_data[key]
    plot_accuracy_loss_curves(combined_history_phase2, 'Courbes de Précision et de Perte pour le Fine-tuning sur le Dataset Fusionné (Phase 2A et 2B)')

# Matrice de Confusion du Modèle Final (Phase 2 - Test Final Fusionné)
if model_phase2_loaded is not None and X_final_test.size > 0:
    y_pred_phase2_probs = model_phase2_loaded.predict(X_final_test)
    y_pred_phase2_int = np.argmax(y_pred_phase2_probs, axis=1)
    plot_confusion_matrix(y_final_test_int, y_pred_phase2_int, EMOTION_LABELS, 'Matrice de Confusion du Modèle Final (Phase 2 - Test Final Fusionné)')

# Comparaison de la Précision Globale : Phase 1, Phase 2, et Baseline
if model_phase1_loaded is not None and model_phase2_loaded is not None and X_fer_test.size > 0 and X_final_test.size > 0:
    print("\n--- Calcul des précisions pour la comparaison globale ---")

    # Phase 1 accuracy
    _, acc_phase1 = model_phase1_loaded.evaluate(X_fer_test, y_fer_test_onehot, verbose=0)
    print(f"Précision Phase 1 (FER-2013 Test): {acc_phase1:.4f}")

    # Phase 2 accuracy
    _, acc_phase2 = model_phase2_loaded.evaluate(X_final_test, y_final_test_onehot, verbose=0)
    print(f"Précision Phase 2 (Final Test): {acc_phase2:.4f}")

    # Baseline (hypothetical)
    acc_baseline = 0.65 # Précision hypothétique de la baseline (à remplacer par une vraie valeur si disponible)
    print(f"Précision Baseline (Hypothétique): {acc_baseline:.4f}")

    accuracies = [acc_phase1, acc_phase2, acc_baseline]
    labels = ['Phase 1 (FER-2013 Test)', 'Phase 2 (Final Test)', 'Baseline (Hypothétique)']

    plot_overall_accuracy_comparison(accuracies, labels, 'Comparaison de la Précision Globale')

"""# Methode 2"""

import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Flatten, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from deepface import DeepFace
import matplotlib.pyplot as plt

# --- 0. Configuration Initiale et Montage de Google Drive ---


# Définition des chemins des datasets
FER2013_PATH = '/content/drive/MyDrive/fer2013'
ELDERLY_DATASET_PATH = '/content/drive/MyDrive/ElderlyEmotionDataset'

# Vérification de l'existence des chemins
if not os.path.exists(FER2013_PATH):
    print(f"Erreur: Le chemin {FER2013_PATH} n'existe pas. Vérifiez le chemin de fer2013.")
    # Optionnel: Télécharger fer2013 si absent. C'est un grand dataset.
    # Ex: !pip install kaggle
    # !mkdir ~/.kaggle
    # !cp kaggle.json ~/.kaggle/
    # !chmod 600 ~/.kaggle/kaggle.json
    # !kaggle datasets download -d msambare/fer2013
    # !unzip fer2013.zip -d /content/drive/MyDrive/fer2013
    exit() # Arrête le script si le dataset n'est pas trouvé
if not os.path.exists(ELDERLY_DATASET_PATH):
    print(f"Erreur: Le chemin {ELDERLY_DATASET_PATH} n'existe pas. Vérifiez le chemin de ElderlyEmotionDataset.")
    exit() # Arrête le script

# Paramètres du modèle
IMG_SIZE = (96, 96) # Taille d'entrée pour MobileNetV2, 48x48 est trop petit
BATCH_SIZE = 32
EPOCHS_PHASE1 = 20 # Nombre d'époques pour le pré-entraînement
EPOCHS_PHASE2 = 30 # Nombre d'époques pour le fine-tuning
NUM_CLASSES = 7 # angry, disgust, fear, happy, neutral, sad, surprise

# Labels d'émotion
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Encoder les labels pour One-Hot Encoding
label_encoder = LabelEncoder()
onehot_encoder = OneHotEncoder(sparse_output=False, categories=[range(NUM_CLASSES)])

# --- 1. Fonction de Chargement et Pré-traitement des Images ---

def load_and_preprocess_images(path, is_fer2013=False, use_deepface_detector=False):
    """
    Charge les images depuis un chemin donné, les redimensionne, convertit en RGB,
    et normalise les pixels. Utilise DeepFace pour la détection si spécifié.
    """
    images = []
    labels = []
    skipped_images_count = 0

    if is_fer2013:
        # Pour FER2013, on parcourt directement les sous-dossiers train/test
        for emotion_folder in os.listdir(path):
            emotion_label = emotion_folder
            if emotion_label not in EMOTION_LABELS: # Skip non-emotion folders like .ipynb_checkpoints
                continue
            emotion_path = os.path.join(path, emotion_folder)
            if not os.path.isdir(emotion_path):
                continue

            print(f"Chargement de {emotion_label} depuis {emotion_path}...")
            for img_name in os.listdir(emotion_path):
                img_path = os.path.join(emotion_path, img_name)
                try:
                    img = cv2.imread(img_path)
                    if img is None:
                        skipped_images_count += 1
                        continue

                    # Convertir en RGB si ce n'est pas déjà fait (FER2013 est souvent en niveaux de gris)
                    if len(img.shape) == 2: # Grayscale
                        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                    elif img.shape[2] == 4: # RGBA
                        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

                    img = cv2.resize(img, IMG_SIZE)
                    images.append(img)
                    labels.append(emotion_label)
                except Exception as e:
                    # print(f"Erreur de chargement/prétraitement d'image {img_path}: {e}")
                    skipped_images_count += 1
                    continue
    else:
        # Pour ElderlyEmotionDataset, chaque sous-dossier est une émotion
        print(f"Chargement et détection de visages pour {path}...")
        for emotion_label in os.listdir(path):
            if emotion_label not in EMOTION_LABELS: # Skip non-emotion folders
                continue
            emotion_folder_path = os.path.join(path, emotion_label)
            if not os.path.isdir(emotion_folder_path):
                continue

            print(f"  Traitement des images de {emotion_label}...")
            for img_name in os.listdir(emotion_folder_path):
                img_path = os.path.join(emotion_folder_path, img_name)
                if not os.path.isfile(img_path): continue
                if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')): continue

                try:
                    img = cv2.imread(img_path)
                    if img is None:
                        skipped_images_count += 1
                        continue

                    # Convertir en RGB si ce n'est pas déjà fait
                    if len(img.shape) == 2: # Grayscale
                        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                    elif img.shape[2] == 4: # RGBA
                        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

                    if use_deepface_detector:
                        # Utilise DeepFace pour la détection de visage et le recadrage
                        # (Backend 'retinaface' est robuste mais plus lent que 'opencv')
                        # enforce_detection=True lève une erreur si aucune face n'est trouvée
                        detected_faces = DeepFace.extract_faces(
                            img_path=img,
                            detector_backend='opencv', # Ou 'opencv' pour plus rapide
                            enforce_detection=True
                        )

                        if len(detected_faces) > 0:
                            # Prend la première face détectée
                            face_area = detected_faces[0]['facial_area']
                            x, y, w, h = face_area['x'], face_area['y'], face_area['w'], face_area['h']
                            face_crop = img[y:y+h, x:x+w]
                            face_crop_resized = cv2.resize(face_crop, IMG_SIZE)
                            images.append(face_crop_resized)
                            labels.append(emotion_label)
                        else:
                            skipped_images_count += 1 # No face detected
                            # print(f"    Aucune face détectée dans {img_name}, ignoré.")
                    else: # Si pas de détection DeepFace, redimensionne juste
                        img_resized = cv2.resize(img, IMG_SIZE)
                        images.append(img_resized)
                        labels.append(emotion_label)

                except Exception as e:
                    # print(f"Erreur de traitement d'image {img_name}: {e}. Ignoré.")
                    skipped_images_count += 1
                    continue

    print(f"Total d'images chargées : {len(images)}. Images ignorées : {skipped_images_count}")

    # Normalisation des pixels à [0, 1] et conversion en numpy array
    images_np = np.array(images).astype('float32') / 255.0

    # Encode les labels
    encoded_labels = label_encoder.fit_transform(labels)
    onehot_labels = onehot_encoder.fit_transform(encoded_labels.reshape(-1, 1))

    return images_np, onehot_labels

# --- 2. Fonction de Construction du Modèle MobileNetV2 ---

def build_mobilenet_model(input_shape, num_classes, fine_tune_from_layer=None):
    """
    Construit le modèle MobileNetV2 avec une tête de classification personnalisée.
    """
    base_model = MobileNetV2(input_shape=input_shape,
                             include_top=False, # Ne pas inclure la tête de classification d'origine
                             weights='imagenet') # Utiliser les poids pré-entraînés sur ImageNet

    # Appliquer le fine-tuning si spécifié
    if fine_tune_from_layer is not None:
        # Geler toutes les couches initialement
        base_model.trainable = True # Set to True, then freeze specific layers
        for layer in base_model.layers:
            if layer.name == fine_tune_from_layer:
                break
            layer.trainable = False
        print(f"Gel des couches de MobileNetV2 jusqu'à '{fine_tune_from_layer}'")
    else:
        # Pour la phase 1 (pré-entraînement), on veut entraîner tout le modèle
        base_model.trainable = True
        print("MobileNetV2 est complètement entraînable pour le pré-entraînement.")

    # Ajouter la tête de classification personnalisée
    x = base_model.output
    x = GlobalAveragePooling2D()(x) # Réduire la dimensionnalité
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    return model

# --- 3. Callbacks d'Entraînement ---

def get_callbacks(model_name, learning_rate):
    """Retourne une liste de callbacks pour l'entraînement."""
    checkpoint_filepath = f'{model_name}_best_model.h5'
    checkpoint = ModelCheckpoint(
        checkpoint_filepath,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=8, # Arrête si la val_loss n'améliore pas après 8 époques
        restore_best_weights=True # Restaurer les poids de la meilleure époque
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2, # Diminue le LR de 0.2
        patience=4, # Après 4 époques sans amélioration
        min_lr=1e-7, # LR minimum
        verbose=1
    )
    return [checkpoint, early_stopping, reduce_lr]

# --- Démarrage du Processus d'Entraînement ---

print("\n### ÉTAPE 1: Pré-entraînement sur FER-2013 ###")

# Chargement et prétraitement de FER-2013
# FER-2013 est chargé en tant que TRAIN et TEST séparés
X_fer_train, y_fer_train = load_and_preprocess_images(os.path.join(FER2013_PATH, 'train'), is_fer2013=True, use_deepface_detector=False)
X_fer_test, y_fer_test = load_and_preprocess_images(os.path.join(FER2013_PATH, 'test'), is_fer2013=True, use_deepface_detector=False)

print(f"FER-2013 Entraînement: {X_fer_train.shape}, Test: {X_fer_test.shape}")

# Augmentation de données pour FER-2013
train_datagen_fer = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)
train_generator_fer = train_datagen_fer.flow(X_fer_train, y_fer_train, batch_size=BATCH_SIZE)

# Construction du modèle pour la Phase 1 (tout entraînable)
model_phase1 = build_mobilenet_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), num_classes=NUM_CLASSES, fine_tune_from_layer=None)
model_phase1.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
model_phase1.summary()

# Entraînement Phase 1
print("\nDébut de l'entraînement de la Phase 1...")
history_phase1 = model_phase1.fit(
    train_generator_fer,
    steps_per_epoch=len(X_fer_train) // BATCH_SIZE,
    epochs=EPOCHS_PHASE1,
    validation_data=(X_fer_test, y_fer_test),
    callbacks=get_callbacks('model_fer_pretrained', 0.001)
)

print("\n### ÉTAPE 2: Adaptation avec transfert de connaissances (Fine-tuning) ###")

# Chargement et prétraitement de ElderlyEmotionDataset (avec détection de visage)
X_elderly, y_elderly = load_and_preprocess_images(ELDERLY_DATASET_PATH, is_fer2013=False, use_deepface_detector=True)
print(f"ElderlyEmotionDataset: {X_elderly.shape}")

# Fusion des données
# On fusionne une partie de FER-2013 avec ElderlyEmotionDataset pour le fine-tuning
# Il est courant de prendre une partie du train_fer pour le fine-tuning
# Ou même tout le train_fer si Elderly est petit
X_merged = np.concatenate((X_fer_train, X_elderly), axis=0)
y_merged = np.concatenate((y_fer_train, y_elderly), axis=0)

print(f"Dataset fusionné (FER-2013 TRAIN + Elderly): {X_merged.shape}")

# Division du dataset fusionné en train/validation/test final
X_final_train, X_temp, y_final_train, y_temp = train_test_split(X_merged, y_merged, test_size=0.2, random_state=42, stratify=y_merged)
X_final_val, X_final_test, y_final_val, y_final_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

print(f"Dataset Final - Entraînement: {X_final_train.shape}, Validation: {X_final_val.shape}, Test: {X_final_test.shape}")


# Augmentation de données pour le dataset fusionné
train_datagen_merged = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode='nearest'
)
train_generator_merged = train_datagen_merged.flow(X_final_train, y_final_train, batch_size=BATCH_SIZE)


# Construction du modèle pour la Phase 2 (chargement des poids de Phase 1)
model_phase2 = build_mobilenet_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), num_classes=NUM_CLASSES, fine_tune_from_layer='input_1') # 'input_1' est la couche d'entrée, gèle rien effectivement
# Une stratégie plus commune de fine-tuning est de geler la base et entraîner la tête, puis dégeler et fine-tuner.

# Charger les meilleurs poids de la phase 1
try:
    model_phase2.load_weights('model_fer_pretrained_best_model.h5')
    print("Poids du modèle pré-entraîné de la Phase 1 chargés avec succès.")
except Exception as e:
    print(f"Erreur lors du chargement des poids de la Phase 1 : {e}. Le modèle sera entraîné à partir des poids ImageNet.")

# Stratégie de Fine-tuning (2 étapes de fine-tuning)
# Étape A: Entraîner la tête de classification uniquement (base_model est figé par défaut avec include_top=False)
print("\nDébut du fine-tuning (Étape A: Entraînement de la tête seulement)...")
# Ici, MobileNetV2 est créé avec include_top=False, ses couches sont entraînable=True par défaut.
# Nous devons donc figer manuellement la base_model si nous voulons entraîner seulement la tête.
base_model_phase2 = model_phase2.layers[0] # Le premier layer est le MobileNetV2 de base
base_model_phase2.trainable = False # Figer la base

model_phase2.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
# model_phase2.summary() # Décommenter pour voir les couches entraînables/non-entraînables

history_phase2_a = model_phase2.fit(
    train_generator_merged,
    steps_per_epoch=len(X_final_train) // BATCH_SIZE,
    epochs=10, # Quelques époques pour entraîner la tête
    validation_data=(X_final_val, y_final_val),
    callbacks=get_callbacks('model_merged_phase2_a', 0.001)
)

# Étape B: Dégeler certaines couches et fine-tuner avec un LR très bas
print("\nDébut du fine-tuning (Étape B: Dégel et entraînement de la base)...")
base_model_phase2.trainable = True # Rendre la base entraînable
# Une pratique courante est de dégeler seulement les dernières couches de la base_model
# Ici, nous dégélons tout pour un fine-tuning plus agressif si souhaité, mais attention à l'overfitting.
# Ou: for layer in base_model_phase2.layers[-30:]: layer.trainable = True # Dégeler les 30 dernières couches par exemple

model_phase2.compile(optimizer=Adam(learning_rate=0.00001), # LR très faible
                     loss='categorical_crossentropy',
                     metrics=['accuracy'])

history_phase2_b = model_phase2.fit(
    train_generator_merged,
    steps_per_epoch=len(X_final_train) // BATCH_SIZE,
    epochs=EPOCHS_PHASE2, # Plus d'époques pour le fine-tuning
    validation_data=(X_final_val, y_final_val),
    callbacks=get_callbacks('model_merged_phase2_b', 0.00001)
)

# Sauvegarder le modèle final
final_model_path = 'final_emotion_recognition_model.h5'
model_phase2.save(final_model_path)
print(f"\nModèle final sauvegardé sous : {final_model_path}")

# --- 4. Évaluation du Modèle Final ---
print("\n### Évaluation du Modèle Final sur le Jeu de Test ###")
loss, accuracy = model_phase2.evaluate(X_final_test, y_final_test, verbose=1)
print(f"Précision finale sur le jeu de test : {accuracy*100:.2f}%")
print(f"Perte finale sur le jeu de test : {loss:.4f}")

# --- Visualisation des Résultats (Optionnel) ---
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history_phase1.history['accuracy'], label='Phase 1 Train Accuracy')
plt.plot(history_phase1.history['val_accuracy'], label='Phase 1 Val Accuracy')
plt.title('Phase 1 - FER-2013 Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history_phase2_b.history['accuracy'], label='Phase 2 Train Accuracy')
plt.plot(history_phase2_b.history['val_accuracy'], label='Phase 2 Val Accuracy')
plt.title('Phase 2 - Merged Dataset Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.show()

import os
import re # Pour l'analyse des logs bruts
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from deepface import DeepFace # Nécessaire pour load_and_preprocess_images
import matplotlib.pyplot as plt
import seaborn as sns # Pour de meilleures visualisations des matrices de confusion
import json # Pour charger les historiques (méthode de sauvegarde préférée)

# Définition des chemins des datasets (DOIVENT CORRESPONDRE À CEUX DE L'ENTRAINEMENT)
FER2013_PATH = '/content/drive/MyDrive/fer2013'
ELDERLY_DATASET_PATH = '/content/drive/MyDrive/ElderlyEmotionDataset'
OUTPUT_MODELS_DIR = '/content/drive/MyDrive' # Le dossier où vous avez sauvegardé les modèles et historiques

# Paramètres du modèle (DOIVENT CORRESPONDRE À CEUX DE L'ENTRAINEMENT)
IMG_SIZE = (96, 96)
BATCH_SIZE = 32 # N'est pas utilisé directement ici, mais conservé pour cohérence
NUM_CLASSES = 7
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Encoder les labels (DOIVENT ÊTRE FIT DE LA MÊME MANIÈRE QU'À L'ENTRAINEMENT)
label_encoder = LabelEncoder()
label_encoder.fit(EMOTION_LABELS) # Fit sur tous les labels possibles
onehot_encoder = OneHotEncoder(sparse_output=False, categories=[range(NUM_CLASSES)])
onehot_encoder.fit(label_encoder.transform(EMOTION_LABELS).reshape(-1, 1))

print("Configuration initiale terminée.")

# --- 1. Fonctions de Chargement et Pré-traitement des Images (Copie de la Cellule 3) ---

def load_and_preprocess_images(path, is_fer2013=False, use_deepface_detector=False):
    """
    Charge les images depuis un chemin donné, les redimensionne, convertit en RGB,
    et normalise les pixels. Utilise DeepFace pour la détection si spécifié.
    Retourne les labels sous forme d'entiers (non-one-hot encodés).
    """
    images = []
    labels = [] # Sera la liste des noms d'émotions (strings)
    skipped_images_count = 0
    detected_faces_count = 0

    print(f"\nChargement et prétraitement depuis : {path}")

    emotion_subdirs = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)) and d in EMOTION_LABELS]

    if not emotion_subdirs and is_fer2013: # Cas FER2013 (train/test subfolders)
        all_sub_images = []
        all_sub_labels = []
        for sub_folder in ['train', 'test']:
            sub_path = os.path.join(path, sub_folder)
            if os.path.exists(sub_path):
                sub_images, sub_raw_labels = load_and_preprocess_images(sub_path, is_fer2013=False, use_deepface_detector=False)
                all_sub_images.extend(sub_images)
                all_sub_labels.extend(sub_raw_labels)
            else:
                print(f"  AVERTISSEMENT: Sous-dossier '{sub_folder}' manquant dans {path}.")

        if not all_sub_images:
            return np.array([]), np.array([])

        images_np = np.array(all_sub_images).astype('float32') / 255.0
        return images_np, np.array(all_sub_labels) # Retourne les labels bruts (strings)


    for emotion_label in emotion_subdirs:
        emotion_folder_path = os.path.join(path, emotion_label)
        print(f"  Traitement des images de {emotion_label} dans {emotion_folder_path}...")

        for img_name in os.listdir(emotion_folder_path):
            img_path = os.path.join(emotion_folder_path, img_name)
            if not os.path.isfile(img_path): continue
            if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')): continue

            try:
                img = cv2.imread(img_path)
                if img is None:
                    skipped_images_count += 1
                    continue

                if len(img.shape) == 2: # Grayscale
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                elif img.shape[2] == 4: # RGBA
                    img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

                if use_deepface_detector:
                    try:
                        # Utilisez le même backend que vous avez utilisé pendant l'entraînement de ElderlyEmotionDataset
                        detected_faces = DeepFace.extract_faces(
                            img_path=img,
                            detector_backend='opencv', # <--- Utilisez 'opencv' ou 'retinaface' selon votre entraînement
                            enforce_detection=True
                        )

                        if len(detected_faces) > 0:
                            face_area = detected_faces[0]['facial_area']
                            x, y, w, h = face_area['x'], face_area['y'], face_area['w'], face_area['h']
                            face_crop = img[y:y+h, x:x+w]
                            face_crop_resized = cv2.resize(face_crop, IMG_SIZE)
                            images.append(face_crop_resized)
                            labels.append(emotion_label)
                            detected_faces_count += 1
                        else:
                            skipped_images_count += 1
                    except ValueError as ve:
                        skipped_images_count += 1
                        continue
                    except Exception as de:
                        skipped_images_count += 1
                        continue
                else:
                    img_resized = cv2.resize(img, IMG_SIZE)
                    images.append(img_resized)
                    labels.append(emotion_label)

            except Exception as e:
                skipped_images_count += 1
                continue

    print(f"  Total d'images chargées pour cette étape : {len(images)}. Visages détectés et chargés : {detected_faces_count}. Images ignorées : {skipped_images_count}")

    if not images:
        return np.array([]), np.array([])

    images_np = np.array(images).astype('float32') / 255.0

    return images_np, np.array(labels) # Retourne les labels sous forme de np.array de strings

# --- 2. Chargement et Préparation des Jeux de Données de Test pour les Graphiques ---

print("\n--- Rechargement des jeux de données de test pour la génération des graphiques ---")

# Chargement de FER-2013 complet (pour le split)
X_fer_combined, y_fer_combined_raw = load_and_preprocess_images(FER2013_PATH, is_fer2013=True, use_deepface_detector=False)

# Vérifier si des données ont été chargées pour FER-2013
if X_fer_combined.size == 0:
    print("AVERTISSEMENT: Aucune image FER-2013 n'a été chargée. Les graphiques Phase 1 et la fusion seront affectés.")
    X_fer_test, y_fer_test_onehot, y_fer_test_int = np.array([]), np.array([]), np.array([])
    X_fer_train_for_merge, y_fer_train_int_for_merge = np.array([]), np.array([])
else:
    y_fer_combined_int = label_encoder.transform(y_fer_combined_raw)

    # Re-split FER-2013 exactly as in Cell 4
    X_fer_train_for_merge, X_fer_test, y_fer_train_int_for_merge, y_fer_test_int = train_test_split(
        X_fer_combined, y_fer_combined_int, test_size=0.2, random_state=42, stratify=y_fer_combined_int
    )
    y_fer_test_onehot = onehot_encoder.transform(y_fer_test_int.reshape(-1, 1))
    print(f"Données de test FER-2013 (X_fer_test): {X_fer_test.shape}, {y_fer_test_onehot.shape}")


# Chargement de ElderlyEmotionDataset
# Utilisez le même use_deepface_detector que dans votre Cellule 5 pendant l'entraînement.
# Par défaut, False si vous avez eu des problèmes.
X_elderly_raw, y_elderly_raw = load_and_preprocess_images(ELDERLY_DATASET_PATH, is_fer2013=False, use_deepface_detector=False) # <--- IMPORTANT: Changez à True si vous l'utilisez avec succès

if X_elderly_raw.size == 0:
    print("AVERTISSEMENT: Aucune image ElderlyEmotionDataset n'a été chargée. Les graphiques finaux seront incomplets.")
    X_final_test, y_final_test_onehot, y_final_test_int = np.array([]), np.array([]), np.array([])
else:
    # Recréer le dataset fusionné et les splits exactement comme dans la Cellule 5
    # Assurez-vous que y_fer_train_int_for_merge est un array 1D d'entiers

    # Convertir y_elderly_raw (strings) en entiers pour la fusion
    y_elderly_int_for_merge = label_encoder.transform(y_elderly_raw)

    X_merged_for_split = np.concatenate((X_fer_train_for_merge, X_elderly_raw), axis=0)
    y_merged_int_for_split = np.concatenate((y_fer_train_int_for_merge, y_elderly_int_for_merge), axis=0) # Concaténer les labels entiers

    # Split to get X_final_test and y_final_test
    _, X_temp, _, y_temp_int = train_test_split(
        X_merged_for_split, y_merged_int_for_split, test_size=0.2, random_state=42, stratify=y_merged_int_for_split
    )
    _, X_final_test, _, y_final_test_int = train_test_split(
        X_temp, y_temp_int, test_size=0.5, random_state=42, stratify=y_temp_int
    )
    y_final_test_onehot = onehot_encoder.transform(y_final_test_int.reshape(-1, 1))

    print(f"Données de test finales (X_final_test) chargées: {X_final_test.shape}, {y_final_test_onehot.shape}")


# --- 3. Chargement des Objets History et des Modèles ---

print("\n--- Chargement des historiques d'entraînement et des modèles ---")

history_phase1_path = os.path.join(OUTPUT_MODELS_DIR, 'history_phase1.json')
history_phase2_a_path = os.path.join(OUTPUT_MODELS_DIR, 'history_phase2_a.json')
history_phase2_b_path = os.path.join(OUTPUT_MODELS_DIR, 'history_phase2_b.json')

history_phase1_data = None
history_phase2_a_data = None
history_phase2_b_data = None

# Tente de charger les historiques depuis les fichiers JSON
try:
    with open(history_phase1_path, 'r') as f:
        history_phase1_data = json.load(f)
    print(f"Historique Phase 1 chargé depuis : {history_phase1_path}")
except Exception as e:
    print(f"Erreur lors du chargement de l'historique Phase 1 (JSON) : {e}. Tentative d'analyse des logs bruts...")

try:
    with open(history_phase2_a_path, 'r') as f:
        history_phase2_a_data = json.load(f)
    with open(history_phase2_b_path, 'r') as f:
        history_phase2_b_data = json.load(f)
    print(f"Historiques Phase 2A et 2B chargés depuis JSON.")
except Exception as e:
    print(f"Erreur lors du chargement des historiques Phase 2 (JSON) : {e}. Tentative d'analyse des logs bruts...")

# --- Logs d'entraînement bruts fournis par l'utilisateur (FALLBACK si JSON échoue) ---
# Ces logs sont stockés ici. S'ils sont trop longs, cela peut rendre la cellule encombrante.
# Il est FORTEMENT recommandé de toujours sauvegarder l'historique en JSON.

logs_phase1_raw_string = """
Début de l'entraînement de la Phase 1...
Epoch 1/20897/897 ━━━━━━━━━━━━━━━━━━━━ 0s 89ms/step - accuracy: 0.3972 - loss: 1.6168
Epoch 1: val_accuracy improved from -inf to 0.40499, saving model to model_fer_pretrained_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 897/897 ━━━━━━━━━━━━━━━━━━━━ 132s 98ms/step - accuracy: 0.3972 - loss: 1.6166 - val_accuracy: 0.4050 - val_loss: 2.2387 - learning_rate: 0.0010
Epoch 2/20  1/897 ━━━━━━━━━━━━━━━━━━━━ 20s 23ms/step - accuracy: 0.4375 - loss: 1.3821
Epoch 2: val_accuracy did not improve from 0.40499897/897 ━━━━━━━━━━━━━━━━━━━━ 1s 2ms/step - accuracy: 0.4375 - loss: 1.3821 - val_accuracy: 0.3979 - val_loss: 2.3035 - learning_rate: 0.0010
Epoch 3/20897/897 ━━━━━━━━━━━━━━━━━━━━ 0s 71ms/step - accuracy: 0.5320 - loss: 1.2654
Epoch 3: val_accuracy improved from 0.40499 to 0.43898, saving model to model_fer_pretrained_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 897/897 ━━━━━━━━━━━━━━━━━━━━ 65s 73ms/step - accuracy: 0.5320 - loss: 1.2654 - val_accuracy: 0.4390 - val_loss: 1.8892 - learning_rate: 0.0010
Epoch 4/20  1/897 ━━━━━━━━━━━━━━━━━━━━ 15s 18ms/step - accuracy: 0.5312 - loss: 1.2247
Epoch 4: val_accuracy improved from 0.43898 to 0.44135, saving model to model_fer_pretrained_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 897/897 ━━━━━━━━━━━━━━━━━━━━ 2s 2ms/step - accuracy: 0.5312 - loss: 1.2247 - val_accuracy: 0.4413 - val_loss: 1.8971 - learning_rate: 0.0010
Epoch 5/20897/897 ━━━━━━━━━━━━━━━━━━━━ 0s 70ms/step - accuracy: 0.5589 - loss: 1.1824
Epoch 5: val_accuracy improved from 0.44135 to 0.44692, saving model to model_fer_pretrained_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 897/897 ━━━━━━━━━━━━━━━━━━━━ 65s 72ms/step - accuracy: 0.5589 - loss: 1.1824 - val_accuracy: 0.4469 - val_loss: 1.6973 - learning_rate: 0.0010
Epoch 6/20  1/897 ━━━━━━━━━━━━━━━━━━━━ 16s 19ms/step - accuracy: 0.6250 - loss: 1.0744
Epoch 6: val_accuracy improved from 0.44692 to 0.44887, saving model to model_fer_pretrained_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 897/897 ━━━━━━━━━━━━━━━━━━━━ 2s 2ms/step - accuracy: 0.6250 - loss: 1.0744 - val_accuracy: 0.4489 - val_loss: 1.7295 - learning_rate: 0.0010
Epoch 7/20897/897 ━━━━━━━━━━━━━━━━━━━━ 0s 70ms/step - accuracy: 0.5802 - loss: 1.1430
Epoch 7: val_accuracy improved from 0.44887 to 0.54472, saving model to model_fer_pretrained_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 897/897 ━━━━━━━━━━━━━━━━━━━━ 65s 73ms/step - accuracy: 0.5802 - loss: 1.1430 - val_accuracy: 0.5447 - val_loss: 1.5515 - learning_rate: 0.0010
Epoch 8/20  1/897 ━━━━━━━━━━━━━━━━━━━━ 16s 19ms/step - accuracy: 0.6250 - loss: 1.1921
Epoch 8: val_accuracy improved from 0.54472 to 0.54514, saving model to model_fer_pretrained_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 897/897 ━━━━━━━━━━━━━━━━━━━━ 2s 2ms/step - accuracy: 0.6250 - loss: 1.1921 - val_accuracy: 0.5451 - val_loss: 1.5246 - learning_rate: 0.0010
Epoch 9/20897/897 ━━━━━━━━━━━━━━━━━━━━ 0s 70ms/step - accuracy: 0.5832 - loss: 1.1292
Epoch 9: val_accuracy improved from 0.54514 to 0.56604, saving model to model_fer_pretrained_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 897/897 ━━━━━━━━━━━━━━━━━━━━ 65s 72ms/step - accuracy: 0.5832 - loss: 1.1292 - val_accuracy: 0.5660 - val_loss: 1.6198 - learning_rate: 0.0010
Epoch 10/20  1/897 ━━━━━━━━━━━━━━━━━━━━ 16s 19ms/step - accuracy: 0.6875 - loss: 0.7630
Epoch 10: val_accuracy did not improve from 0.56604897/897 ━━━━━━━━━━━━━━━━━━━━ 1s 2ms/step - accuracy: 0.6875 - loss: 0.7630 - val_accuracy: 0.5659 - val_loss: 1.6206 - learning_rate: 0.0010
Epoch 11/20897/897 ━━━━━━━━━━━━━━━━━━━━ 0s 70ms/step - accuracy: 0.5951 - loss: 1.0982
Epoch 11: val_accuracy did not improve from 0.56604897/897 ━━━━━━━━━━━━━━━━━━━━ 64s 72ms/step - accuracy: 0.5951 - loss: 1.0982 - val_accuracy: 0.4748 - val_loss: 1.8206 - learning_rate: 0.0010
Epoch 12/20  1/897 ━━━━━━━━━━━━━━━━━━━━ 15s 17ms/step - accuracy: 0.7500 - loss: 0.8582
Epoch 12: val_accuracy did not improve from 0.56604
Epoch 12: ReduceLROnPlateau reducing learning rate to 0.00020000000949949026.897/897 ━━━━━━━━━━━━━━━━━━━━ 1s 2ms/step - accuracy: 0.7500 - loss: 0.8582 - val_accuracy: 0.4790 - val_loss: 1.7910 - learning_rate: 0.0010
Epoch 13/20897/897 ━━━━━━━━━━━━━━━━━━━━ 0s 71ms/step - accuracy: 0.6336 - loss: 0.9927
Epoch 13: val_accuracy improved from 0.56604 to 0.64001, saving model to model_fer_pretrained_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 897/897 ━━━━━━━━━━━━━━━━━━━━ 66s 73ms/step - accuracy: 0.6336 - loss: 0.9927 - val_accuracy: 0.6400 - val_loss: 1.0048 - learning_rate: 2.0000e-04
Epoch 14/20  1/897 ━━━━━━━━━━━━━━━━━━━━ 15s 18ms/step - accuracy: 0.6562 - loss: 0.8980
Epoch 14: val_accuracy did not improve from 0.64001897/897 ━━━━━━━━━━━━━━━━━━━━ 1s 2ms/step - accuracy: 0.6562 - loss: 0.8980 - val_accuracy: 0.6399 - val_loss: 1.0049 - learning_rate: 2.0000e-04
Epoch 15/20897/897 ━━━━━━━━━━━━━━━━━━━━ 0s 70ms/step - accuracy: 0.6500 - loss: 0.9344
Epoch 15: val_accuracy improved from 0.64001 to 0.64795, saving model to model_fer_pretrained_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 897/897 ━━━━━━━━━━━━━━━━━━━━ 65s 73ms/step - accuracy: 0.6500 - loss: 0.9344 - val_accuracy: 0.6480 - val_loss: 0.9538 - learning_rate: 2.0000e-04
Epoch 16/20  1/897 ━━━━━━━━━━━━━━━━━━━━ 16s 19ms/step - accuracy: 0.5938 - loss: 1.1848
Epoch 16: val_accuracy did not improve from 0.64795897/897 ━━━━━━━━━━━━━━━━━━━━ 1s 1ms/step - accuracy: 0.5938 - loss: 1.1848 - val_accuracy: 0.6477 - val_loss: 0.9540 - learning_rate: 2.0000e-04
Epoch 17/20897/897 ━━━━━━━━━━━━━━━━━━━━ 0s 70ms/step - accuracy: 0.6674 - loss: 0.9100
Epoch 17: val_accuracy improved from 0.64795 to 0.65492, saving model to model_fer_pretrained_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 897/897 ━━━━━━━━━━━━━━━━━━━━ 65s 72ms/step - accuracy: 0.6674 - loss: 0.9101 - val_accuracy: 0.6549 - val_loss: 0.9431 - learning_rate: 2.0000e-04
Epoch 18/20  1/897 ━━━━━━━━━━━━━━━━━━━━ 15s 18ms/step - accuracy: 0.6875 - loss: 0.7174
Epoch 18: val_accuracy improved from 0.65492 to 0.65534, saving model to model_fer_pretrained_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 897/897 ━━━━━━━━━━━━━━━━━━━━ 2s 2ms/step - accuracy: 0.6875 - loss: 0.7174 - val_accuracy: 0.6553 - val_loss: 0.9441 - learning_rate: 2.0000e-04
Epoch 19/20897/897 ━━━━━━━━━━━━━━━━━━━━ 0s 71ms/step - accuracy: 0.6741 - loss: 0.8897
Epoch 19: val_accuracy did not improve from 0.65534897/897 ━━━━━━━━━━━━━━━━━━━━ 65s 73ms/step - accuracy: 0.6741 - loss: 0.8897 - val_accuracy: 0.6415 - val_loss: 0.9620 - learning_rate: 2.0000e-04
Epoch 20/20  1/897 ━━━━━━━━━━━━━━━━━━━━ 15s 17ms/step - accuracy: 0.5938 - loss: 1.1266
Epoch 20: val_accuracy did not improve from 0.65534897/897 ━━━━━━━━━━━━━━━━━━━━ 1s 1ms/step - accuracy: 0.5938 - loss: 1.1266 - val_accuracy: 0.6418 - val_loss: 0.9606 - learning_rate: 2.0000e-04
"""

logs_phase2_a_raw_string = """
Début du fine-tuning (Étape A: Entraînement de la tête seulement)...
Epoch 1/10883/883 ━━━━━━━━━━━━━━━━━━━━ 0s 81ms/step - accuracy: 0.6132 - loss: 1.0548
Epoch 1: val_accuracy improved from -inf to 0.64734, saving model to model_merged_phase2_a_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 883/883 ━━━━━━━━━━━━━━━━━━━━ 91s 93ms/step - accuracy: 0.6132 - loss: 1.0548 - val_accuracy: 0.6473 - val_loss: 0.9412 - learning_rate: 0.0010
Epoch 2/10  1/883 ━━━━━━━━━━━━━━━━━━━━ 7s 9ms/step - accuracy: 0.7188 - loss: 0.9044
Epoch 2: val_accuracy did not improve from 0.64734883/883 ━━━━━━━━━━━━━━━━━━━━ 1s 926us/step - accuracy: 0.7188 - loss: 0.9044 - val_accuracy: 0.6465 - val_loss: 0.9410 - learning_rate: 0.0010
Epoch 3/10883/883 ━━━━━━━━━━━━━━━━━━━━ 0s 72ms/step - accuracy: 0.6275 - loss: 1.0366
Epoch 3: val_accuracy improved from 0.64734 to 0.65130, saving model to model_merged_phase2_a_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 883/883 ━━━━━━━━━━━━━━━━━━━━ 64s 73ms/step - accuracy: 0.6275 - loss: 1.0366 - val_accuracy: 0.6513 - val_loss: 0.9358 - learning_rate: 0.0010
Epoch 4/10  1/883 ━━━━━━━━━━━━━━━━━━━━ 7s 8ms/step - accuracy: 0.6562 - loss: 1.0692
Epoch 4: val_accuracy did not improve from 0.65130883/883 ━━━━━━━━━━━━━━━━━━━━ 1s 790us/step - accuracy: 0.6562 - loss: 1.0692 - val_accuracy: 0.6505 - val_loss: 0.9363 - learning_rate: 0.0010
Epoch 5/10883/883 ━━━━━━━━━━━━━━━━━━━━ 0s 71ms/step - accuracy: 0.6229 - loss: 1.0320
Epoch 5: val_accuracy improved from 0.65130 to 0.65158, saving model to model_merged_phase2_a_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 883/883 ━━━━━━━━━━━━━━━━━━━━ 64s 72ms/step - accuracy: 0.6228 - loss: 1.0320 - val_accuracy: 0.6516 - val_loss: 0.9343 - learning_rate: 0.0010
Epoch 6/10  1/883 ━━━━━━━━━━━━━━━━━━━━ 7s 8ms/step - accuracy: 0.4062 - loss: 1.3765
Epoch 6: val_accuracy did not improve from 0.65158883/883 ━━━━━━━━━━━━━━━━━━━━ 1s 859us/step - accuracy: 0.4062 - loss: 1.3765 - val_accuracy: 0.6516 - val_loss: 0.9341 - learning_rate: 0.0010
Epoch 7/10883/883 ━━━━━━━━━━━━━━━━━━━━ 0s 71ms/step - accuracy: 0.6241 - loss: 1.0367
Epoch 7: val_accuracy did not improve from 0.6515883/883 ━━━━━━━━━━━━━━━━━━━━ 63s 72ms/step - accuracy: 0.6241 - loss: 1.0367 - val_accuracy: 0.6507 - val_loss: 0.9411 - learning_rate: 0.0010
Epoch 8/10  1/883 ━━━━━━━━━━━━━━━━━━━━ 6s 7ms/step - accuracy: 0.6875 - loss: 1.0905
Epoch 8: val_accuracy did not improve from 0.65158883/883 ━━━━━━━━━━━━━━━━━━━━ 1s 810us/step - accuracy: 0.6875 - loss: 1.0905 - val_accuracy: 0.6485 - val_loss: 0.9421 - learning_rate: 0.0010
Epoch 9/10883/883 ━━━━━━━━━━━━━━━━━━━━ 0s 72ms/step - accuracy: 0.6274 - loss: 1.0281
Epoch 9: val_accuracy did not improve from 0.65158883/883 ━━━━━━━━━━━━━━━━━━━━ 64s 73ms/step - accuracy: 0.6274 - loss: 1.0281 - val_accuracy: 0.6496 - val_loss: 0.9378 - learning_rate: 0.0010
Epoch 10/10  1/883 ━━━━━━━━━━━━━━━━━━━━ 6s 8ms/step - accuracy: 0.6562 - loss: 0.8638
Epoch 10: val_accuracy did not improve from 0.65158
Epoch 10: ReduceLROnPlateau reducing learning rate to 0.00020000000949949026.883/883 ━━━━━━━━━━━━━━━━━━━━ 1s 853us/step - accuracy: 0.6562 - loss: 0.8638 - val_accuracy: 0.6496 - val_loss: 0.9382 - learning_rate: 0.0010
"""

logs_phase2_b_raw_string = """
Début du fine-tuning (Étape B: Dégel et entraînement de la base)...
Epoch 1/30883/883 ━━━━━━━━━━━━━━━━━━━━ 0s 74ms/step - accuracy: 0.6208 - loss: 1.0360
Epoch 1: val_accuracy improved from -inf to 0.65045, saving model to model_merged_phase2_b_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 883/883 ━━━━━━━━━━━━━━━━━━━━ 80s 82ms/step - accuracy: 0.6208 - loss: 1.0360 - val_accuracy: 0.6505 - val_loss: 0.9306 - learning_rate: 1.0000e-05
Epoch 2/30  1/883 ━━━━━━━━━━━━━━━━━━━━ 8s 10ms/step - accuracy: 0.6250 - loss: 0.8923
Epoch 2: val_accuracy did not improve from 0.65045883/883 ━━━━━━━━━━━━━━━━━━━━ 1s 918us/step - accuracy: 0.6250 - loss: 0.8923 - val_accuracy: 0.6505 - val_loss: 0.9306 - learning_rate: 1.0000e-05
Epoch 3/30883/883 ━━━━━━━━━━━━━━━━━━━━ 0s 71ms/step - accuracy: 0.6204 - loss: 1.0221
Epoch 3: val_accuracy did not improve from 0.65045883/883 ━━━━━━━━━━━━━━━━━━━━ 64s 72ms/step - accuracy: 0.6204 - loss: 1.0222 - val_accuracy: 0.6499 - val_loss: 0.9297 - learning_rate: 1.0000e-05
Epoch 4/30  1/883 ━━━━━━━━━━━━━━━━━━━━ 28s 32ms/step - accuracy: 0.5938 - loss: 0.9002
Epoch 4: val_accuracy did not improve from 0.65045883/883 ━━━━━━━━━━━━━━━━━━━━ 1s 955us/step - accuracy: 0.5938 - loss: 0.9002 - val_accuracy: 0.6499 - val_loss: 0.9297 - learning_rate: 1.0000e-05
Epoch 5/30883/883 ━━━━━━━━━━━━━━━━━━━━ 0s 71ms/step - accuracy: 0.6203 - loss: 1.0341
Epoch 5: val_accuracy did not improve from 0.65045883/883 ━━━━━━━━━━━━━━━━━━━━ 64s 72ms/step - accuracy: 0.6203 - loss: 1.0340 - val_accuracy: 0.6502 - val_loss: 0.9293 - learning_rate: 1.0000e-05
Epoch 6/30  1/883 ━━━━━━━━━━━━━━━━━━━━ 7s 9ms/step - accuracy: 0.5625 - loss: 1.0674
Epoch 6: val_accuracy did not improve from 0.65045883/883 ━━━━━━━━━━━━━━━━━━━━ 1s 908us/step - accuracy: 0.5625 - loss: 1.0674 - val_accuracy: 0.6505 - val_loss: 0.9293 - learning_rate: 1.0000e-05
Epoch 7/30883/883 ━━━━━━━━━━━━━━━━━━━━ 0s 72ms/step - accuracy: 0.6277 - loss: 1.0149
Epoch 7: val_accuracy improved from 0.65045 to 0.65130, saving model to model_merged_phase2_b_best_model.h5WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`. 883/883 ━━━━━━━━━━━━━━━━━━━━ 65s 73ms/step - accuracy: 0.6277 - loss: 1.0149 - val_accuracy: 0.6513 - val_loss: 0.9290 - learning_rate: 1.0000e-05
Epoch 8/30  1/883 ━━━━━━━━━━━━━━━━━━━━ 7s 8ms/step - accuracy: 0.5625 - loss: 1.0581
Epoch 8: val_accuracy did not improve from 0.65130883/883 ━━━━━━━━━━━━━━━━━━━━ 1s 813us/step - accuracy: 0.5625 - loss: 1.0581 - val_accuracy: 0.6513 - val_loss: 0.9290 - learning_rate: 1.0000e-05
Epoch 9/30883/883 ━━━━━━━━━━━━━━━━━━━━ 0s 71ms/step - accuracy: 0.6257 - loss: 1.0105
Epoch 9: val_accuracy did not improve from 0.65130883/883 ━━━━━━━━━━━━━━━━━━━━ 64s 72ms/step - accuracy: 0.6257 - loss: 1.0105 - val_accuracy: 0.6510 - val_loss: 0.9289 - learning_rate: 1.0000e-05
Epoch 10/30  1/883 ━━━━━━━━━━━━━━━━━━━━ 7s 8ms/step - accuracy: 0.5312 - loss: 1.1948
Epoch 10: val_accuracy did not improve from 0.65130883/883 ━━━━━━━━━━━━━━━━━━━━ 1s 820us/step - accuracy: 0.5312 - loss: 1.1948 - val_accuracy: 0.6510 - val_loss: 0.9289 - learning_rate: 1.0000e-05
Epoch 11/30883/883 ━━━━━━━━━━━━━━━━━━━━ 0s 71ms/step - accuracy: 0.6266 - loss: 1.0139
Epoch 11: val_accuracy did not improve from 0.65130883/883 ━━━━━━━━━━━━━━━━━━━━ 64s 72ms/step - accuracy: 0.6265 - loss: 1.0139 - val_accuracy: 0.6488 - val_loss: 0.9292 - learning_rate: 1.0000e-05
Epoch 12/30  1/883 ━━━━━━━━━━━━━━━━━━━━ 7s 9ms/step - accuracy: 0.5625 - loss: 1.0155
Epoch 12: val_accuracy did not improve from 0.65130883/883 ━━━━━━━━━━━━━━━━━━━━ 1s 790us/step - accuracy: 0.5625 - loss: 1.0155 - val_accuracy: 0.6488 - val_loss: 0.9292 - learning_rate: 1.0000e-05
Epoch 13/30883/883 ━━━━━━━━━━━━━━━━━━━━ 0s 71ms/step - accuracy: 0.6298 - loss: 1.0176
Epoch 13: val_accuracy did not improve from 0.65130
Epoch 13: ReduceLROnPlateau reducing learning rate to 1.9999999494757505e-06.883/883 ━━━━━━━━━━━━━━━━━━━━ 64s 72ms/step - accuracy: 0.6298 - loss: 1.0176 - val_accuracy: 0.6493 - val_loss: 0.9291 - learning_rate: 1.0000e-05
Epoch 14/30  1/883 ━━━━━━━━━━━━━━━━━━━━ 6s 7ms/step - accuracy: 0.6875 - loss: 0.9431
Epoch 14: val_accuracy did not improve from 0.65130883/883 ━━━━━━━━━━━━━━━━━━━━ 1s 760us/step - accuracy: 0.6875 - loss: 0.9431 - val_accuracy: 0.6493 - val_loss: 0.9291 - learning_rate: 2.0000e-06
Epoch 15/30883/883 ━━━━━━━━━━━━━━━━━━━━ 0s 72ms/step - accuracy: 0.6246 - loss: 1.0239
Epoch 15: val_accuracy did not improve from 0.65130883/883 ━━━━━━━━━━━━━━━━━━━━ 64s 72ms/step - accuracy: 0.6246 - loss: 1.0239 - val_accuracy: 0.6493 - val_loss: 0.9291 - learning_rate: 2.0000e-06
Epoch 16/30  1/883 ━━━━━━━━━━━━━━━━━━━━ 6s 7ms/step - accuracy: 0.6562 - loss: 1.0192
Epoch 16: val_accuracy did not improve from 0.65130883/883 ━━━━━━━━━━━━━━━━━━━━ 1s 860us/step - accuracy: 0.6562 - loss: 1.0192 - val_accuracy: 0.6493 - val_loss: 0.9291 - learning_rate: 2.0000e-06
Epoch 17/30883/883 ━━━━━━━━━━━━━━━━━━━━ 0s 71ms/step - accuracy: 0.6244 - loss: 1.0270
Epoch 17: val_accuracy did not improve from 0.65130
Epoch 17: ReduceLROnPlateau reducing learning rate to 3.999999989900971e-07.883/883 ━━━━━━━━━━━━━━━━━━━━ 64s 72ms/step - accuracy: 0.6244 - loss: 1.0270 - val_accuracy: 0.6496 - val_loss: 0.9290 - learning_rate: 2.0000e-06
"""

# Si les fichiers JSON ne sont pas chargés, utiliser les logs bruts
if history_phase1_data is None:
    print("Analyse des logs bruts pour l'historique de la Phase 1.")
    history_phase1_data = parse_training_logs(logs_phase1_raw_string)

if history_phase2_a_data is None:
    print("Analyse des logs bruts pour l'historique de la Phase 2A.")
    history_phase2_a_data = parse_training_logs(logs_phase2_a_raw_string)

if history_phase2_b_data is None:
    print("Analyse des logs bruts pour l'historique de la Phase 2B.")
    history_phase2_b_data = parse_training_logs(logs_phase2_b_raw_string)


model_phase1_path = os.path.join(OUTPUT_MODELS_DIR, 'model_fer_pretrained_best_model.h5')
model_phase2_path = os.path.join(OUTPUT_MODELS_DIR, 'final_emotion_recognition_model.h5')

model_phase1_loaded = None
model_phase2_loaded = None

try:
    model_phase1_loaded = load_model(model_phase1_path)
    print(f"Modèle Phase 1 chargé depuis : {model_phase1_path}")
except Exception as e:
    print(f"Erreur lors du chargement du modèle Phase 1 : {e}. Les graphiques pour Phase 1 ne pourront pas être générés.")

try:
    model_phase2_loaded = load_model(model_phase2_path)
    print(f"Modèle Phase 2 chargé depuis : {model_phase2_path}")
except Exception as e:
    print(f"Erreur lors du chargement du modèle Phase 2 : {e}. Les graphiques finaux ne pourront pas être générés.")


# --- 3. Fonctions de Traçage ---

def plot_accuracy_loss_curves(history_data, title_prefix, start_epoch=0):
    """
    Trace les courbes d'accuracy et de perte à partir d'un dictionnaire d'historique.
    Peut combiner plusieurs historiques si fournis dans une liste.
    """
    if not history_data or not isinstance(history_data, dict):
        print(f"Pas de données d'historique valides disponibles pour '{title_prefix}'.")
        return

    # Si history_data est une liste, combiner les historiques (non utilisé dans ce setup, mais utile pour fonction générale)
    if isinstance(history_data, list):
        combined_history = {}
        for h_dict in history_data:
            for key, values in h_dict.items():
                combined_history.setdefault(key, []).extend(values)
        history_data = combined_history

    # Vérifier si les clés essentielles existent et qu'elles ne sont pas vides
    if not all(key in history_data and history_data[key] for key in ['accuracy', 'val_accuracy', 'loss', 'val_loss']):
        print(f"L'historique pour '{title_prefix}' ne contient pas toutes les clés nécessaires ou elles sont vides.")
        return

    epochs = range(start_epoch, start_epoch + len(history_data['accuracy']))

    plt.figure(figsize=(12, 5))

    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history_data['accuracy'], 'bo-', label='Train Accuracy')
    plt.plot(epochs, history_data['val_accuracy'], 'ro-', label='Validation Accuracy')
    plt.title(f'{title_prefix} - Précision')
    plt.xlabel('Époques')
    plt.ylabel('Précision')
    plt.legend()
    plt.grid(True)

    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history_data['loss'], 'bo-', label='Train Loss')
    plt.plot(epochs, history_data['val_loss'], 'ro-', label='Validation Loss')
    plt.title(f'{title_prefix} - Perte')
    plt.xlabel('Époques')
    plt.ylabel('Perte')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(y_true_int, y_pred_int, classes, title):
    """Trace une matrice de confusion."""
    if y_true_int.size == 0 or y_pred_int.size == 0:
        print(f"Pas de données pour la matrice de confusion '{title}'.")
        return

    cm = confusion_matrix(y_true_int, y_pred_int)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.xlabel('Prédiction')
    plt.ylabel('Vraie Valeur')
    plt.tight_layout()
    plt.show()

def plot_overall_accuracy_comparison(accuracies, labels, title):
    """Trace un graphique à barres comparant les précisions globales."""
    if not accuracies:
        print(f"Pas de données pour le graphique comparatif '{title}'.")
        return

    plt.figure(figsize=(10, 6))
    sns.barplot(x=labels, y=accuracies, palette='viridis')
    plt.title(title)
    plt.xlabel('Modèle/Phase')
    plt.ylabel('Précision (Accuracy)')
    plt.ylim(0, 1) # Ensure Y-axis goes from 0 to 1
    for index, value in enumerate(accuracies):
        plt.text(index, value + 0.02, f'{value:.2%}', color='black', ha='center')
    plt.tight_layout()
    plt.show()

# --- 4. Génération des Graphiques et Matrices ---

# Courbes de Précision et de Perte pour le Pré-entraînement sur FER-2013 (Phase 1)
if history_phase1_data is not None:
    plot_accuracy_loss_curves(history_phase1_data, 'Courbes de Précision et de Perte pour le Pré-entraînement sur FER-2013 (Phase 1)')

# Matrice de Confusion du Modèle Pré-entraîné sur FER-2013 (Phase 1)
if model_phase1_loaded is not None and X_fer_test.size > 0:
    y_pred_phase1_probs = model_phase1_loaded.predict(X_fer_test)
    y_pred_phase1_int = np.argmax(y_pred_phase1_probs, axis=1)
    plot_confusion_matrix(y_fer_test_int, y_pred_phase1_int, EMOTION_LABELS, 'Matrice de Confusion du Modèle Pré-entraîné sur FER-2013 (Phase 1)')

# Courbes de Précision et de Perte pour le Fine-tuning sur le Dataset Fusionné (Phase 2A et 2B)
if history_phase2_a_data is not None and history_phase2_b_data is not None:
    # Combiner les historiques de la phase 2A et 2B
    combined_history_phase2 = {}

    # Obtenir la liste des clés (accuracy, loss, val_accuracy, val_loss)
    keys_to_combine = ['accuracy', 'loss', 'val_accuracy', 'val_loss']

    for key in keys_to_combine:
        combined_history_phase2[key] = history_phase2_a_data.get(key, []) + history_phase2_b_data.get(key, [])

    # Déterminer l'époque de début pour la phase 2B
    start_epoch_phase2b = len(history_phase2_a_data.get('accuracy', []))

    plot_accuracy_loss_curves(combined_history_phase2, 'Courbes de Précision et de Perte pour le Fine-tuning sur le Dataset Fusionné (Phase 2A et 2B)', start_epoch=0) # start_epoch 0 car on combine les deux

# Matrice de Confusion du Modèle Final (Phase 2 - Test Final Fusionné)
if model_phase2_loaded is not None and X_final_test.size > 0:
    y_pred_phase2_probs = model_phase2_loaded.predict(X_final_test)
    y_pred_phase2_int = np.argmax(y_pred_phase2_probs, axis=1)
    plot_confusion_matrix(y_final_test_int, y_pred_phase2_int, EMOTION_LABELS, 'Matrice de Confusion du Modèle Final (Phase 2 - Test Final Fusionné)')

# Comparaison de la Précision Globale : Phase 1, Phase 2, et Baseline
if model_phase1_loaded is not None and model_phase2_loaded is not None and X_fer_test.size > 0 and X_final_test.size > 0:
    print("\n--- Calcul des précisions pour la comparaison globale ---")

    # Phase 1 accuracy
    # Assurez-vous que X_fer_test et y_fer_test_onehot ne sont pas vides
    if X_fer_test.size > 0:
        _, acc_phase1 = model_phase1_loaded.evaluate(X_fer_test, y_fer_test_onehot, verbose=0)
        print(f"Précision Phase 1 (FER-2013 Test): {acc_phase1:.4f}")
    else:
        acc_phase1 = 0.0
        print("Données de test FER-2013 non disponibles pour évaluer la Phase 1.")

    # Phase 2 accuracy
    # Assurez-vous que X_final_test et y_final_test_onehot ne sont pas vides
    if X_final_test.size > 0:
        _, acc_phase2 = model_phase2_loaded.evaluate(X_final_test, y_final_test_onehot, verbose=0)
        print(f"Précision Phase 2 (Test Final): {acc_phase2:.4f}")
    else:
        acc_phase2 = 0.0
        print("Données de test finales non disponibles pour évaluer la Phase 2.")

    # Baseline (hypothetical)
    acc_baseline = 0.65 # Précision hypothétique de la baseline
    print(f"Précision Baseline (Hypothétique): {acc_baseline:.4f}")

    accuracies = [acc_phase1, acc_phase2, acc_baseline]
    labels = ['Phase 1 (Test FER-2013)', 'Phase 2 (Test Final)', 'Baseline (Hypothétique)']

    plot_overall_accuracy_comparison(accuracies, labels, 'Comparaison de la Précision Globale')

"""# DeepFace et OpenCV"""

import os
import cv2
import numpy as np
from deepface import DeepFace
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns # Pour de meilleures visualisations des matrices de confusion

# --- 0. Configuration Initiale et Montage de Google Drive ---

# Définition des chemins des datasets (DOIVENT CORRESPONDRE À VOS CHEMINS RÉELS)
FER2013_PATH = '/content/drive/MyDrive/fer2013' # Si vous voulez aussi analyser FER2013
ELDERLY_DATASET_PATH = '/content/drive/MyDrive/ElderlyEmotionDataset'

# Vérification de l'existence des chemins
if not os.path.exists(ELDERLY_DATASET_PATH):
    print(f"Erreur: Le chemin {ELDERLY_DATASET_PATH} n'existe pas. Vérifiez le chemin de ElderlyEmotionDataset.")
    exit() # Arrête le script si le dataset n'est pas trouvé

# Backend de détection pour DeepFace
# 'opencv' est généralement plus rapide et moins exigeant que 'retinaface'
DEFAULT_DETECTOR_BACKEND = 'opencv'

# Labels d'émotion attendus dans vos dossiers
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Encodeur de labels (pour convertir les noms d'émotions en entiers)
label_encoder = LabelEncoder()
label_encoder.fit(EMOTION_LABELS) # Fit l'encoder sur toutes les classes possibles dès le début

print("Configuration initiale terminée.")

# --- 1. Fonction d'Analyse du Dataset avec DeepFace ---

def analyze_dataset_with_deepface(dataset_root_path, detector_backend):
    """
    Parcourt un dataset d'images organisé par dossiers d'émotions,
    utilise DeepFace pour analyser les émotions et collecte les résultats.

    Args:
        dataset_root_path (str): Chemin racine du dataset (ex: '/content/drive/MyDrive/ElderlyEmotionDataset').
        detector_backend (str): Backend de détection de visage pour DeepFace (ex: 'opencv', 'retinaface').

    Returns:
        tuple: (list of true labels, list of predicted labels)
    """
    true_labels = []
    predicted_labels = []
    skipped_images_count = 0

    print(f"\nDébut de l'analyse du dataset : {dataset_root_path} avec DeepFace ({detector_backend} detector).")

    # Parcourir les sous-dossiers d'émotion
    emotion_subdirs = [d for d in os.listdir(dataset_root_path) if os.path.isdir(os.path.join(dataset_root_path, d)) and d in EMOTION_LABELS]

    if not emotion_subdirs:
        print(f"AVERTISSEMENT: Aucun sous-dossier d'émotion valide trouvé dans {dataset_root_path}. Vérifiez la structure.")
        return [], []

    for current_emotion_folder in emotion_subdirs:
        folder_path = os.path.join(dataset_root_path, current_emotion_folder)
        print(f"  Analyse des images dans : {current_emotion_folder}...")

        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)

            if not os.path.isfile(img_path): continue
            if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')): continue

            try:
                img = cv2.imread(img_path)
                if img is None:
                    # print(f"    AVERTISSEMENT: Impossible de lire l'image : {img_name}. Ignoré.")
                    skipped_images_count += 1
                    continue

                # DeepFace.analyze prend en charge la détection de visage interne
                analysis_results = DeepFace.analyze(
                    img_path=img,
                    actions=['emotion'],
                    enforce_detection=False, # Ne lève pas d'erreur si aucune face n'est trouvée, retourne []
                    detector_backend=detector_backend
                )

                if len(analysis_results) > 0:
                    # Si une ou plusieurs faces sont détectées, prend la dominante du premier visage
                    dominant_emotion = analysis_results[0]['dominant_emotion']
                    true_labels.append(current_emotion_folder)
                    predicted_labels.append(dominant_emotion)
                else:
                    # print(f"    Aucune face détectée dans : {img_name}. Ignoré.")
                    skipped_images_count += 1
                    continue

            except Exception as e:
                # print(f"    Erreur d'analyse pour {img_name}: {e}. Ignoré.")
                skipped_images_count += 1
                continue

    print(f"\nAnalyse terminée. Images analysées : {len(true_labels)}. Images ignorées : {skipped_images_count}")
    return true_labels, predicted_labels

# --- 2. Exécution de l'Analyse et Génération des Résultats ---

print("\n### DÉBUT DE L'ANALYSE DEEPFACE SUR ELDERLYEMOTIONDATASET ###")

# Exécute l'analyse pour le ElderlyEmotionDataset
y_true_elderly_raw, y_pred_elderly_raw = analyze_dataset_with_deepface(ELDERLY_DATASET_PATH, DEFAULT_DETECTOR_BACKEND)

if not y_true_elderly_raw:
    print("Aucune donnée analysée pour ElderlyEmotionDataset. Impossible de générer des rapports.")
else:
    # Convertir les labels string en entiers pour sklearn (pour les matrices de confusion)
    y_true_elderly_int = label_encoder.transform(y_true_elderly_raw)
    y_pred_elderly_int = label_encoder.transform(y_pred_elderly_raw)

    print("\n--- Rapport de Classification DeepFace sur ElderlyEmotionDataset ---")
    print(classification_report(y_true_elderly_int, y_pred_elderly_int, target_names=EMOTION_LABELS, zero_division=0))

    # Matrice de Confusion
    print("\n--- Matrice de Confusion DeepFace sur ElderlyEmotionDataset ---")
    cm = confusion_matrix(y_true_elderly_int, y_pred_elderly_int)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=EMOTION_LABELS, yticklabels=EMOTION_LABELS)
    plt.title(f"Matrice de Confusion DeepFace ({DEFAULT_DETECTOR_BACKEND} detector) sur ElderlyEmotionDataset")
    plt.xlabel('Prédiction')
    plt.ylabel('Vraie Valeur')
    plt.tight_layout()
    plt.show()

    # Précision Globale
    accuracy = np.sum(np.array(y_true_elderly_raw) == np.array(y_pred_elderly_raw)) / len(y_true_elderly_raw)
    print(f"\n--- Précision Globale DeepFace sur ElderlyEmotionDataset : {accuracy*100:.2f}% ---")

print("\n### FIN DE L'ANALYSE ###")

# --- OPTIONNEL : Analyse de FER-2013 si vous le souhaitez ---
# if os.path.exists(FER2013_PATH):
#     print("\n### DÉBUT DE L'ANALYSE DEEPFACE SUR FER-2013 (OPTIONNEL) ###")
#     # Note: FER-2013 a des sous-dossiers train/test. Vous devrez peut-être adapter analyze_dataset_with_deepface
#     # ou l'appeler deux fois pour train et test.
#     # Pour simplifier, on peut juste analyser le dossier 'test' ou 'train'
#     fer2013_test_path = os.path.join(FER2013_PATH, 'test')
#     if os.path.exists(fer2013_test_path):
#         y_true_fer_test_raw, y_pred_fer_test_raw = analyze_dataset_with_deepface(fer2013_test_path, DEFAULT_DETECTOR_BACKEND)
#         if y_true_fer_test_raw:
#             y_true_fer_test_int = label_encoder.transform(y_true_fer_test_raw)
#             y_pred_fer_test_int = label_encoder.transform(y_pred_fer_test_raw)
#             print("\n--- Rapport de Classification DeepFace sur FER-2013 Test ---")
#             print(classification_report(y_true_fer_test_int, y_pred_fer_test_int, target_names=EMOTION_LABELS, zero_division=0))
#             cm_fer = confusion_matrix(y_true_fer_test_int, y_pred_fer_test_int)
#             plt.figure(figsize=(8, 7))
#             sns.heatmap(cm_fer, annot=True, fmt='d', cmap='Blues', xticklabels=EMOTION_LABELS, yticklabels=EMOTION_LABELS)
#             plt.title(f"Matrice de Confusion DeepFace ({DEFAULT_DETECTOR_BACKEND} detector) sur FER-2013 Test")
#             plt.xlabel('Prédiction')
#             plt.ylabel('Vraie Valeur')
#             plt.tight_layout()
#             plt.show()
#     else:
#         print(f"Le dossier de test FER-2013 ({fer2013_test_path}) n'existe pas. Ignoré.")
#     print("\n### FIN DE L'ANALYSE OPTIONNELLE DEEPFACE SUR FER-2013 ###")

"""# Temps reel"""

!pip install streamlit-webrtc

!pip install streamlit pyngrok deepface opencv-python tf-keras av

# Commented out IPython magic to ensure Python compatibility.
# %%writefile app.py
# import streamlit as st
# import cv2
# import numpy as np
# from deepface import DeepFace
# import matplotlib.pyplot as plt
# import time
# from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode
# import av # Nécessaire pour streamlit_webrtc
# 
# # --- Configuration de l'Application ---
# st.set_page_config(page_title="Détection d'Émotions Faciales", layout="centered")
# 
# # Backend de détection pour DeepFace (pour les images uploadées et la webcam)
# # 'opencv' est un bon compromis vitesse/précision pour le temps réel.
# DEFAULT_DETECTOR_BACKEND = 'opencv'
# 
# st.title("😊 Détection d'Émotions Faciales")
# st.markdown("""
# Bienvenue dans l'application de détection d'émotions faciales !
# Vous pouvez télécharger une image ou activer la webcam pour l'analyse en temps réel.
# """)
# 
# st.warning("🚨 **Important :** DeepFace fonctionne mieux avec des visages clairs, bien éclairés et frontaux.")
# 
# # --- Classe de transformation vidéo pour la Webcam (WebRTC) ---
# class DeepfaceEmotionTransformer(VideoTransformerBase):
#     def __init__(self):
#         # Initialise DeepFace seulement une fois pour éviter de recharger le modèle à chaque frame
#         self.detector_backend = DEFAULT_DETECTOR_BACKEND
#         # Une petite astuce pour s'assurer que DeepFace télécharge ses modèles au début du stream
#         try:
#             _ = DeepFace.analyze(np.zeros((100, 100, 3), dtype=np.uint8), actions=['emotion'], enforce_detection=False, detector_backend=self.detector_backend)
#         except Exception:
#             pass # Ignorer l'erreur si l'initialisation ne trouve pas de visage sur l'image vide
# 
#     def transform(self, frame: av.VideoFrame) -> av.VideoFrame:
#         # Convertir la frame WebRTC (PyAV) en tableau NumPy OpenCV (BGR)
#         img = frame.to_ndarray(format="bgr24")
# 
#         # Retourner l'image horizontalement pour un effet miroir plus naturel
#         img = cv2.flip(img, 1)
# 
#         try:
#             # Analyser les émotions avec DeepFace
#             analysis_results = DeepFace.analyze(
#                 img_path=img,
#                 actions=['emotion'],
#                 enforce_detection=False, # Ne lève pas d'erreur si pas de visage
#                 detector_backend=self.detector_backend
#             )
# 
#             if analysis_results and len(analysis_results) > 0:
#                 for face in analysis_results:
#                     region = face['region']
#                     dominant_emotion = face['dominant_emotion']
#                     emotion_scores = face['emotion']
# 
#                     x, y, w, h = region['x'], region['y'], region['w'], region['h']
# 
#                     # Dessiner le cadre autour du visage
#                     cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2) # Cadre bleu
# 
#                     # Afficher l'émotion dominante et sa probabilité
#                     prob_dominant = emotion_scores[dominant_emotion]
#                     text = f"{dominant_emotion.capitalize()} ({prob_dominant:.1f}%)"
#                     cv2.putText(img, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2, cv2.LINE_AA)
#         except Exception:
#             # Gérer les erreurs d'analyse sans arrêter le flux
#             pass # Ignorer pour maintenir le flux vidéo
# 
#         # Retourner la frame modifiée
#         return av.VideoFrame.from_ndarray(img, format="bgr24")
# 
# # --- Section Télécharger une Image ---
# st.subheader("Analyse d'Image Statique")
# uploaded_file = st.file_uploader("Choisissez une image...", type=["jpg", "jpeg", "png"])
# 
# if uploaded_file is not None:
#     file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
#     img = cv2.imdecode(file_bytes, 1)
# 
#     st.image(img, channels="BGR", caption="Image Téléchargée", use_column_width=True)
#     st.write("")
#     st.subheader("Résultats de l'Analyse :")
# 
#     try:
#         analysis_results = DeepFace.analyze(
#             img_path=img,
#             actions=['emotion'],
#             enforce_detection=True,
#             detector_backend=DEFAULT_DETECTOR_BACKEND
#         )
# 
#         if len(analysis_results) == 0:
#             st.error("❌ Aucun visage détecté dans l'image. Veuillez essayer une autre image.")
#         else:
#             st.success(f"✅ {len(analysis_results)} visage(s) détecté(s) dans l'image.")
# 
#             for i, result in enumerate(analysis_results):
#                 st.markdown(f"---")
#                 st.subheader(f"Analyse du Visage {i+1} :")
# 
#                 region = result['region']
#                 x, y, w, h = region['x'], region['y'], region['w'], region['h']
# 
#                 img_display = img.copy()
#                 cv2.rectangle(img_display, (x, y), (x+w, y+h), (0, 255, 0), 2)
# 
#                 face_crop = img[y:y+h, x:x+w]
#                 st.image(face_crop, channels="BGR", caption=f"Visage Détecté {i+1}", width=200)
# 
#                 st.write(f"**Émotion Dominante :** **`{result['dominant_emotion'].upper()}`**")
# 
#                 st.write("---")
#                 st.write("##### Probabilités des Émotions :")
#                 emotion_scores = result['emotion']
# 
#                 fig, ax = plt.subplots(figsize=(8, 4))
#                 emotions = list(emotion_scores.keys())
#                 probabilities = list(emotion_scores.values())
# 
#                 sorted_emotions_prob = sorted(zip(probabilities, emotions), reverse=True)
#                 sorted_probabilities = [prob for prob, _ in sorted_emotions_prob]
#                 sorted_emotions = [emo for _, emo in sorted_emotions_prob]
# 
#                 ax.barh(sorted_emotions, sorted_probabilities, color='skyblue')
#                 ax.set_xlabel("Probabilité (%)")
#                 ax.set_title(f"Probabilités des Émotions pour le Visage {i+1}")
#                 ax.set_xlim(0, 100)
#                 for index, value in enumerate(sorted_probabilities):
#                     ax.text(value + 1, index, f"{value:.2f}%", va='center')
#                 st.pyplot(fig)
#                 plt.close(fig)
# 
#     except ValueError as e:
#         st.error(f"❌ Une erreur est survenue lors de l'analyse : {e}. Cela signifie généralement qu'aucun visage n'a été détecté ou que l'image est trop floue.")
#     except Exception as e:
#         st.error(f"Une erreur inattendue est survenue : {e}")
# 
# # --- Section Webcam en Temps Réel (avec st.checkbox comme demandé) ---
# st.markdown("---")
# st.subheader("Analyse Webcam en Temps Réel")
# 
# # Utilisation du checkbox comme dans votre code initial
# enable_webcam = st.checkbox("Activer la Webcam (Expérimental)", key="enable_webcam_checkbox")
# 
# if enable_webcam:
#     st.warning("La fonctionnalité webcam est expérimentale et nécessite les permissions du navigateur. Notez que DeepFace télécharge des modèles au premier usage, ce qui peut prendre du temps.")
# 
#     # Le composant webrtc_streamer gère les boutons "Start/Stop" et le flux.
#     ctx = webrtc_streamer(
#         key="emotion_detection_webrtc",
#         mode=WebRtcMode.SENDRECV, # Bidirectionnel (envoie le flux, reçoit le flux transformé)
#         rtc_configuration={
#             "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
#         },
#         video_transformer_factory=DeepfaceEmotionTransformer,
#         media_stream_constraints={"video": True, "audio": False},
#         async_transform=True, # Exécute le transformateur en asynchrone pour de meilleures perfs
#     )
# 
#     if ctx.video_processor:
#         st.info("Webcam démarrée et analyse en cours. Regardez la caméra pour voir les émotions détectées !")
#     else:
#         st.write("Cliquez sur 'Démarrer' ci-dessus (dans le widget webrtc) pour lancer l'analyse de la webcam.")
#         st.info("Si la webcam ne démarre pas, vérifiez les permissions de votre navigateur.")
# 
# st.markdown("""
# ---
# Créé avec DeepFace et Streamlit.
# """)

!ngrok authtoken 2yZLhIUUEt5Csj0zLmOycbLaFLb_2dvET1chkTHqBo9LJqJZa

# Run Streamlit in the background and expose it via ngrok
from pyngrok import ngrok
import subprocess

# Kill any existing ngrok tunnels
ngrok.kill()

# Start Streamlit in the background
# It's important to run Streamlit on port 80 (or any other port if 80 is busy)
# and then tell ngrok to tunnel that specific port.
# By default, Streamlit runs on 8501.
port = 8501
subprocess.Popen(["streamlit", "run", "app.py", "--server.port", str(port), "--server.headless", "true"])

# Open a ngrok tunnel to the Streamlit port
public_url = ngrok.connect(port)
print(f"Your Streamlit app is live at: {public_url}")

# This cell will keep running while the Streamlit app is active.
# To stop it, you might need to interrupt the Colab cell execution (e.g., "Runtime" -> "Interrupt execution").