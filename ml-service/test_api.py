import urllib.request
import json
import sys

def test_health():
    try:
        response = urllib.request.urlopen("http://localhost:8000/docs", timeout=5)
        print("[SUCCESS] FastAPI microservice is reachable!")
        return True
    except Exception as e:
        print(f"[FAIL] FastAPI microservice not reachable: {e}")
        return False

if __name__ == "__main__":
    test_health()
