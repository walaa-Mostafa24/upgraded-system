from fastapi import FastAPI
import joblib
import pandas as pd

# 1. هنا بنعرف السيرفر (اكتبيها هنا)
app = FastAPI() 

# 2. تحميل الملفات (اتأكدي إن الأسماء دي هي اللي عندك في الفولدر)
model = joblib.load("heart_model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

# 3. أول صفحة للتأكد إن السيرفر شغال
@app.get("/")
def home():
    return {"message": "API Running ✅"}

# 4. كود التوقع (Prediction)
@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    df = pd.get_dummies(df)
    df = df.reindex(columns=columns, fill_value=0)
    df_scaled = scaler.transform(df)
    prob = model.predict_proba(df_scaled)[0][1]
    result = "Heart Disease" if prob >= 0.5 else "No Heart Disease"
    return {
        "result": result,
        "probability": round(prob*100, 2)
    }