FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt backend/requirements_backend.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements_backend.txt faiss-cpu

COPY src/ ./src/
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY data/ ./data/
COPY models/ ./models/
COPY results/ ./results/

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
