'use client';

import { useState } from 'react';

export default function PredictionComponent() {
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  // دالة إرسال البيانات للـ FastAPI Backend
  const handlePredict = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);

    // بيانات المريض المطابقة لشروط الـ Pydantic Schema
    const patientData = {
      age: 65,
      time_in_hospital: 7,
      num_lab_procedures: 45,
      num_procedures: 3,
      num_medications: 20,
      number_inpatient: 2
    };

    try {
      const response = await fetch('http://127.0.0.1:8000/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(patientData),
      });

      if (!response.ok) {
        throw new Error('فشل الاتصال بالسيرفر أو بيانات غير صالحة');
      }

      const data = await response.json();
      setResult(data); // حفظ النتيجة لعرضها على الشاشة
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="p-6 max-w-md mx-auto bg-white rounded-xl shadow-md space-y-4">
      <h2 className="text-xl font-bold text-gray-800">PharmaLens - فحص تنبؤ إعادة التنويم</h2>
      
      <button
        onClick={handlePredict}
        disabled={loading}
        className="w-full py-2 px-4 bg-blue-600 text-white font-semibold rounded-lg shadow-md hover:bg-blue-700 disabled:bg-gray-400"
      >
        {loading ? 'جاري الفحص...' : 'إرسال بيانات المريض للتنبؤ'}
      </button>

      {/* عرض النتيجة في حال نجاح الطلب */}
      {result && (
        <div className="mt-4 p-4 bg-green-50 border border-green-200 rounded-lg">
          <p className="text-green-800 font-medium">الحالة: {result.status}</p>
          <p className="text-gray-700">نسبة خطر إعادة التنويم: <span className="font-bold">{result.predicted_readmission_risk * 100}%</span></p>
          <p className={`font-bold ${result.high_risk_flag ? 'text-red-600' : 'text-green-600'}`}>
            حالة الخطورة العالية: {result.high_risk_flag ? 'نعم (High Risk)' : 'لا (Low Risk)'}
          </p>
        </div>
      )}

      {/* عرض الخطأ في حال حدوث مشكلة */}
      {error && (
        <div className="mt-4 p-4 bg-red-50 border border-red-200 rounded-lg text-red-700">
          خطأ: {error}
        </div>
      )}
    </div>
  );
}