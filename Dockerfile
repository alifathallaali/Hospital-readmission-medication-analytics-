# 1. استخدام صورة بايثون رسمية وخفيفة
FROM python:3.12-slim

# 2. تحديد مجلد العمل داخل الـ Container
WORKDIR /app

# 3. نسخ ملف المتطلبات أولاً للاستفادة من خاصية الـ caching
COPY requirements.txt .

# 4. تثبيت المكتبات المطلوبة داخل الـ Container
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 5. نسخ باقي ملفات المشروع (api/, models/, etc.)
COPY . .

# 6. فتح المنفذ (Port) الذي يعمل عليه FastAPI
EXPOSE 8000

# 7. الأمر الافتراضي لتشغيل السيرفر عبر Uvicorn
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]