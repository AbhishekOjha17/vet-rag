import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("UNSTRUCTURED_API_KEY")

if not API_KEY:
    raise Exception("❌ UNSTRUCTURED_API_KEY missing in .env")

print("API Key Loaded:", "YES" if API_KEY else "NO")

headers = {
    "accept": "application/json",
    "Authorization": f"Bearer {API_KEY}",
}

url = "https://platform.unstructuredapp.io/api/v1"

print("Testing:", url)

try:
    r = requests.get(url, headers=headers, timeout=30)

    print("Status Code:", r.status_code)
    print("Content-Type:", r.headers.get("content-type"))

    try:
        print("JSON:", r.json())
    except:
        print("TEXT:", r.text[:1000])

    if r.status_code in [200, 401, 403, 404]:
        print("\n✅ Host reachable. API key request reached server.")
        if r.status_code in [401, 403]:
            print("❌ Key is invalid / unauthorized.")
        elif r.status_code == 404:
            print("⚠️ Base route exists but may not be a direct API resource. Key may still be valid.")
        else:
            print("✅ Key likely valid.")
    else:
        print("\n⚠️ Unexpected response.")

except requests.exceptions.ConnectionError as e:
    print("\n❌ Could not even reach platform host")
    print(e)

except requests.exceptions.Timeout:
    print("\n❌ Request timed out")

except Exception as e:
    print("\n❌ Unexpected error")
    print(e)