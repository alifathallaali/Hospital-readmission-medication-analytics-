# api/main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from api.schemas import PatientPredictionRequest
import pandas as pd
import joblib
import os

app = FastAPI(
    title="PharmaLens Readmission & Clinical Intelligence API",
    version="2.1.0",
    description="Production-grade FastAPI backend integrated with ML model and CORS enabled for Next.js and Streamlit."
)

# 🌐 إعدادات الـ CORS للسماح لتطبيق Streamlit Cloud و Next.js والتطوير المحلي بالاتصال بالسيرفر
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8501",
    "http://127.0.0.1:8501",
    "https://alifathallaali-hospital-readmission-medication-a-apphome-rjqfxi.streamlit.app",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# تحديد مسار ملف الموديل المحفوظ
MODEL_PATH = os.path.join("models", "readmission_model.joblib")

# متغير لتخزين الموديل
ml_model = None

@app.on_event("startup")
def load_model():
    """تحميل نموذج الذكاء الاصطناعي تلقائياً أول ما السيرفر يبدأ"""
    global ml_model
    try:
        if os.path.exists(MODEL_PATH):
            ml_model = joblib.load(MODEL_PATH)
            print("تم تحميل نموذج الذكاء الاصطناعي بنجاح!")
        else:
            print(f"تحذير: لم يتم العثور على ملف الموديل في المسار {MODEL_PATH}. سيتم استخدام وضع المحاكاة مؤقتاً.")
    except Exception as e:
        print(f"خطأ أثناء تحميل الموديل: {e}")

@app.get("/")
def read_root():
    return {
        "status": "online",
        "message": "Welcome to PharmaLens Clinical Intelligence API - Phase 10 & CORS Ready",
        "docs_url": "/docs"
    }

@app.post("/predict")
def predict_readmission(payload: PatientPredictionRequest):
    try:
        # تحويل بيانات المدخلات إلى DataFrame متوافقة مع الموديل
        input_data = pd.DataFrame([payload.model_dump()])
        
        if ml_model is not None:
            # التنبؤ باستخدام الموديل الحقيقي
            probabilities = ml_model.predict_proba(input_data)
            risk_score = float(probabilities[0][1]) # احتمال إعادة التنويم
        else:
            # وضع احتياطي في حال لم يُرفع ملف الموديل بعد
            risk_score = 0.35 if payload.time_in_hospital < 5 else 0.70
            
        is_high_risk = risk_score > 0.5
        
        return {
            "status": "success",
            "predicted_readmission_risk": round(risk_score, 4),
            "high_risk_flag": is_high_risk,
            "received_data": payload.model_dump()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))