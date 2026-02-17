FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
# Install only necessary packages for inference to keep image small if possible
# But for simplicity we use the same requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Set python path so we can import from src
ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
