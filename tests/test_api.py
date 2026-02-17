from fastapi.testclient import TestClient
from api.app import app
import os

client = TestClient(app)

def test_read_main():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Welcome to the Image Classifier API"}

# Note: /predict test requires a real image file or mocking
# We skip complex integration tests here for brevity in this prototype phase
