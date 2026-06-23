from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing import image as keras_image
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import io
from PIL import Image
import os

app = FastAPI(title="Plant Disease Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Disease knowledge base ──────────────────────────────────────────────────
data = {
    'disease': [
        'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
        'Background_without_leaves', 'Blueberry___healthy', 'Cherry___Powdery_mildew', 'Cherry___healthy',
        'Corn___Cercospora_leaf_spot Gray_leaf_spot', 'Corn___Common_rust', 'Corn___Northern_Leaf_Blight', 'Corn___healthy',
        'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
        'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
        'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
        'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
        'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
        'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
        'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
    ],
    'severity': [
        'moderate', 'severe', 'moderate', 'none', 'none', 'none', 'mild', 'none', 'moderate', 'moderate', 'severe', 'none',
        'severe', 'severe', 'moderate', 'none', 'severe', 'moderate', 'none', 'moderate', 'none', 'moderate', 'severe', 'none',
        'none', 'none', 'mild', 'moderate', 'none', 'moderate', 'moderate', 'severe', 'mild', 'moderate', 'mild', 'moderate', 'severe', 'severe', 'none'
    ],
    'nitrogen': [45,35,40,60,0,50,42,58,48,50,45,65,30,28,32,55,35,40,58,42,58,35,28,55,55,60,45,38,55,42,40,30,45,38,45,40,32,35,60],
    'phosphorus': [32,26,30,42,0,35,28,42,32,35,30,45,24,22,26,40,28,28,42,30,44,28,22,38,38,40,32,26,40,30,30,25,35,28,32,30,24,26,40],
    'potassium': [48,58,50,40,0,45,48,38,48,45,50,38,62,65,58,38,60,52,38,50,36,55,65,42,42,40,45,55,40,52,50,60,45,55,48,50,62,58,40],
    'temperature': [20,22,18,21,0,20,18,20,27,30,28,28,24,26,25,25,30,25,24,28,27,22,18,24,22,26,28,22,23,27,25,20,28,26,30,26,30,25,27],
    'humidity': [78,82,80,65,0,70,75,60,72,70,75,60,88,90,85,62,85,78,62,80,64,85,92,68,68,65,72,82,65,78,80,90,75,82,70,80,88,85,65],
    'soil_ph': [6.2,6.0,6.1,6.8,0.0,5.5,6.2,6.5,6.4,6.5,6.3,7.0,5.8,5.5,5.8,6.5,6.0,6.2,6.6,6.3,6.7,5.8,5.3,6.5,6.0,6.8,6.5,5.8,6.0,6.3,6.0,5.5,6.5,6.2,6.5,6.2,5.8,6.0,6.8],
    'fertilizer': ['Captan','Thiophanate_Methyl','Myclobutanil','NPK_19-19-19','N/A','NPK_19-19-19','Sulfur_dust','NPK_19-19-19','Mancozeb','Propiconazole','Azoxystrobin','Urea','Mancozeb','Fosetyl_Aluminium','Copper_Oxychloride','NPK_19-19-19','Tetracycline_antibiotics','Copper_Oxychloride','NPK_19-19-19','Copper_Hydroxide','NPK_19-19-19','Mancozeb','Metalaxyl','NPK_19-19-19','NPK_19-19-19','NPK_19-19-19','Potassium_Bicarbonate','Captan','NPK_19-19-19','Copper_Hydroxide','Mancozeb','Metalaxyl','Chlorothalonil','Mancozeb','Abamectin','Azoxystrobin','Imidacloprid','Carbendazim','NPK_19-19-19'],
    'dosage': ['2g/L','1.5g/L','1ml/L','5g/L','N/A','5g/L','3g/L','5g/L','2.5g/L','1ml/L','1ml/L','3g/L','2.5g/L','3g/L','2.5g/L','5g/L','1g/L','2.5g/L','5g/L','3g/L','5g/L','2.5g/L','2g/L','5g/L','5g/L','5g/L','5g/L','2g/L','5g/L','3g/L','2.5g/L','2g/L','2g/L','2.5g/L','1ml/L','1ml/L','0.5ml/L','1g/L','5g/L'],
    'organic_alt': ['Neem oil 3ml/L','Neem oil 3ml/L','Sulfur spray 0.3%','Vermicompost','N/A','Vermicompost','Sulfur spray 0.3%','Vermicompost','Neem oil 3ml/L','Neem oil 3ml/L','Neem oil 3ml/L','Vermicompost','Bordeaux mixture 1%','Bordeaux mixture 1%','Neem oil 3ml/L','Vermicompost','No organic cure — remove infected trees','Bordeaux mixture 1%','Vermicompost','Neem oil 3ml/L','Vermicompost','Neem oil 3ml/L','Trichoderma 5g/L','Vermicompost','Vermicompost','Vermicompost','Baking soda spray 5g/L','Neem oil 3ml/L','Vermicompost','Neem oil 3ml/L','Neem oil 3ml/L','Trichoderma 5g/L','Neem oil 3ml/L','Neem oil 3ml/L','Neem oil 3ml/L','Neem oil 3ml/L','Yellow sticky traps + Neem oil','Neem oil 3ml/L','Vermicompost']
}

# ── Build fertilizer model on startup ──────────────────────────────────────
df = pd.DataFrame(data)
ref_df = df.set_index('disease')

np.random.seed(42)
N_AUGMENT = 30
augmented_rows = []
for _, row in df.iterrows():
    for _ in range(N_AUGMENT):
        new_row = row.copy()
        if row['nitrogen'] > 0:
            new_row['nitrogen'] = max(0, row['nitrogen'] + np.random.normal(0, 3))
            new_row['phosphorus'] = max(0, row['phosphorus'] + np.random.normal(0, 2))
            new_row['potassium'] = max(0, row['potassium'] + np.random.normal(0, 3))
            new_row['temperature'] = row['temperature'] + np.random.normal(0, 1.5)
            new_row['humidity'] = np.clip(row['humidity'] + np.random.normal(0, 3), 0, 100)
            new_row['soil_ph'] = np.clip(row['soil_ph'] + np.random.normal(0, 0.2), 0, 14)
        augmented_rows.append(new_row)

df_aug = pd.DataFrame(augmented_rows).reset_index(drop=True)

le_severity   = LabelEncoder().fit(df_aug['severity'])
le_fertilizer = LabelEncoder().fit(df_aug['fertilizer'])
le_dosage     = LabelEncoder().fit(df_aug['dosage'])
le_organic    = LabelEncoder().fit(df_aug['organic_alt'])

df_aug['severity_enc']   = le_severity.transform(df_aug['severity'])
df_aug['fertilizer_enc'] = le_fertilizer.transform(df_aug['fertilizer'])
df_aug['dosage_enc']     = le_dosage.transform(df_aug['dosage'])
df_aug['organic_enc']    = le_organic.transform(df_aug['organic_alt'])

disease_dummies  = pd.get_dummies(df_aug['disease'], prefix='disease')
disease_ohe_cols = list(disease_dummies.columns)
df_aug = pd.concat([df_aug, disease_dummies], axis=1)

le_disease = LabelEncoder().fit(df_aug['disease'])
df_aug['disease_enc'] = le_disease.transform(df_aug['disease'])

feature_cols = list(disease_ohe_cols) + ['nitrogen','phosphorus','potassium','temperature','humidity','soil_ph']
X = df_aug[feature_cols]
y = df_aug[['severity_enc','fertilizer_enc','dosage_enc','organic_enc']]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=df_aug['disease_enc']
)
fert_model = MultiOutputClassifier(
    RandomForestClassifier(n_estimators=300, max_features=None, random_state=42)
)
fert_model.fit(X_train, y_train)

# ── Load CNN model ──────────────────────────────────────────────────────────
MODEL_PATH = os.environ.get("MODEL_PATH", "plant_disease_Model2.keras")
cnn_model = tf.keras.models.load_model(MODEL_PATH)
class_names = list(df['disease'])

IMG_SIZE = (224, 224)
preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

# ── Helper ──────────────────────────────────────────────────────────────────
def recommend_fertilizer(disease_name, N, P, K, temp, humidity, ph):
    disease_vector = {col: 0 for col in disease_ohe_cols}
    matching_col = f"disease_{disease_name}"
    if matching_col not in disease_vector:
        raise ValueError(f"Disease '{disease_name}' not in knowledge base.")
    disease_vector[matching_col] = 1

    row = {**disease_vector, 'nitrogen': N, 'phosphorus': P, 'potassium': K,
           'temperature': temp, 'humidity': humidity, 'soil_ph': ph}
    features_df = pd.DataFrame([row])[feature_cols]
    pred = fert_model.predict(features_df)[0]
    return {
        'severity':            le_severity.inverse_transform([pred[0]])[0],
        'fertilizer':          le_fertilizer.inverse_transform([pred[1]])[0],
        'dosage':              le_dosage.inverse_transform([pred[2]])[0],
        'organic_alternative': le_organic.inverse_transform([pred[3]])[0],
    }

# ── Routes ──────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"message": "Plant Disease Detection API is running 🌿"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    nitrogen:    float = None,
    phosphorus:  float = None,
    potassium:   float = None,
    temperature: float = None,
    humidity:    float = None,
    soil_ph:     float = None,
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB").resize(IMG_SIZE)
    img_array = keras_image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds      = cnn_model.predict(img_array, verbose=0)[0]
    pred_idx   = int(np.argmax(preds))
    disease    = class_names[pred_idx]
    confidence = float(preds[pred_idx])

    ref_row    = ref_df.loc[disease]
    N   = ref_row['nitrogen']    if nitrogen    is None else nitrogen
    P   = ref_row['phosphorus']  if phosphorus  is None else phosphorus
    K   = ref_row['potassium']   if potassium   is None else potassium
    T   = ref_row['temperature'] if temperature is None else temperature
    H   = ref_row['humidity']    if humidity    is None else humidity
    PH  = ref_row['soil_ph']     if soil_ph     is None else soil_ph

    fert = recommend_fertilizer(disease, N, P, K, T, H, PH)

    # top-3 predictions
    top3_idx = np.argsort(preds)[::-1][:3]
    top3 = [{"disease": class_names[i], "confidence": round(float(preds[i]) * 100, 2)} for i in top3_idx]

    return JSONResponse({
        "predicted_disease": disease,
        "confidence":        round(confidence * 100, 2),
        "top_predictions":   top3,
        "severity":          fert['severity'],
        "fertilizer":        fert['fertilizer'],
        "dosage":            fert['dosage'],
        "organic_alternative": fert['organic_alternative'],
        "inputs_used": {"N": N, "P": P, "K": K, "temperature": T, "humidity": H, "soil_ph": PH}
    })
