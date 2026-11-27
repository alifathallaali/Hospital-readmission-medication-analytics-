
export interface PatientPredictionPayload {
  age: number;
  time_in_hospital: number;
  num_lab_procedures: number;
  num_procedures: number;
  num_medications: number;
  number_inpatient: number;
}

export interface PredictionResponse {
  status: string;
  predicted_readmission_risk: number;
  high_risk_flag: boolean;
  received_data: PatientPredictionPayload;
}

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export async function predictReadmissionRisk(
  payload: PatientPredictionPayload
): Promise<PredictionResponse> {
  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
    cache: "no-store",
  });

  if (!response.ok) {
    let errorDetail = `فشل الطلب من السيرفر (Status: ${response.status})`;
    try {
      const errorBody = await response.json();
      if (errorBody?.detail) {
        errorDetail =
          typeof errorBody.detail === "string"
            ? errorBody.detail
            : JSON.stringify(errorBody.detail);
      }
    } catch {
      // تجاهل خطأ تحليل JSON إذا لم يكن الرد بصيغة JSON
    }
    throw new Error(errorDetail);
  }

  return response.json();
}