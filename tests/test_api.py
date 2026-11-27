# tests/test_api.py
from fastapi.testclient import TestClient
from api.main import app, ml_model
import pandas as pd

client = TestClient(app)

def test_read_root():
    """اختبار أن السيرفر يعمل واستجابة الصفحة الرئيسية صحيحة"""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "Phase 10" in data["message"]

def test_predict_readmission_ml_integration():
    """اختبار نقطة التنبؤ والتأكد من إرجاع نسبة الخطر وحالة الخطورة بدقة"""
    payload = {
        "age": 65,
        "time_in_hospital": 7,
        "num_lab_procedures": 45,
        "num_procedures": 3,
        "num_medications": 20,
        "number_inpatient": 2
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert data["status"] == "success"
    assert "predicted_readmission_risk" in data
    assert isinstance(data["predicted_readmission_risk"], float)
    assert isinstance(data["high_risk_flag"], bool)
    
    # التأكد أن النسبة محصورة بين 0 و 1 (لأنها احتمال / Probability)
    assert 0.0 <= data["predicted_readmission_risk"] <= 1.0

def test_predict_readmission_validation_error():
    """اختبار رفض البيانات غير الصالحة عبر قواعد Pydantic الصارمة"""
    invalid_payload = {
        "age": 130,  # عمر غير مسموح به (أكثر من 120)
        "time_in_hospital": 3,
        "num_lab_procedures": 20,
        "num_procedures": 1,
        "num_medications": 10,
        "number_inpatient": 0
    }
    
    response = client.post("/predict", json=invalid_payload)
    # يجب أن يرفضها السيرفر ويرجع خطأ 422 (Unprocessable Entity)
    assert response.status_code == 422