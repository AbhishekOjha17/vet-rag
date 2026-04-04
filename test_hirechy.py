import requests
import json
import os 
import dotenv
dotenv.load_dotenv()
API_URL = os.getenv("UNSTRUCTURED_API_URL")
API_KEY = os.getenv("UNSTRUCTURED_API_KEY")

with open("sample.pdf", "rb") as f:
    files = {"files": ("sample.pdf", f, "application/pdf")}
    data = {
        "strategy": "hi_res",
        "coordinates": "true",
        "extract_images": "false",
        "extract_tables": "false",
        "detect_headings": "true"   # This is the key parameter
    }
    headers = {"unstructured-api-key": API_KEY}
    response = requests.post(API_URL, files=files, data=data, headers=headers, timeout=300)
    result = response.json()

# Print hierarchy by looking at parent_id
for elem in result:
    parent = elem.get("metadata", {}).get("parent_id")
    if parent:
        print(f"{elem['type']} '{elem['text'][:50]}' is child of {parent}")