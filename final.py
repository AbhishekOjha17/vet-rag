import os
import socket
import requests
from urllib.parse import urlparse
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("UNSTRUCTURED_API_KEY")

PLATFORM_TEST_URL = "https://platform.unstructuredapp.io/api/v1/sources/"
LEGACY_PARTITION_URL = "https://api.unstructuredapp.io/general/v0/general"

if not API_KEY:
    raise Exception("❌ UNSTRUCTURED_API_KEY missing in .env")

def test_platform_key():
    print("=== 1) Testing API Key on Platform Endpoint ===")
    print("URL:", PLATFORM_TEST_URL)

    headers = {
        "accept": "application/json",
        "unstructured-api-key": API_KEY,
    }

    try:
        r = requests.get(PLATFORM_TEST_URL, headers=headers, timeout=30)

        print("Status Code:", r.status_code)
        print("Content-Type:", r.headers.get("content-type"))

        try:
            print("Response JSON:", r.json())
        except:
            print("Raw Response:", r.text[:1000])

        if r.status_code == 200:
            print("✅ API key is VALID and working.\n")
            return True
        elif r.status_code in [401, 403]:
            print("❌ API key is INVALID / unauthorized.\n")
            return False
        else:
            print("⚠️ Unexpected response, but request reached server.\n")
            return False

    except Exception as e:
        print("❌ Platform API test failed:", e, "\n")
        return False

def test_legacy_dns():
    print("=== 2) Testing Legacy Parsing Endpoint Reachability ===")
    print("URL:", LEGACY_PARTITION_URL)

    host = urlparse(LEGACY_PARTITION_URL).netloc

    try:
        ip = socket.gethostbyname(host)
        print(f"✅ DNS OK -> {host} -> {ip}")
        return True
    except Exception as e:
        print(f"❌ DNS FAILED -> {e}")
        return False

def test_legacy_partition():
    print("\n=== 3) Testing Legacy Partition API ===")

    headers = {
        "accept": "application/json",
        "unstructured-api-key": API_KEY,
    }

    files = {
        "files": ("test.txt", b"This is a test document for Unstructured parsing.")
    }

    data = {
        "strategy": "fast"
    }

    try:
        r = requests.post(
            LEGACY_PARTITION_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=60
        )

        print("Status Code:", r.status_code)

        try:
            print("Response JSON:", r.json())
        except:
            print("Raw Response:", r.text[:1000])

        if r.status_code == 200:
            print("✅ Legacy parsing endpoint also works.")
        elif r.status_code in [401, 403]:
            print("❌ Legacy endpoint reachable, but auth failed.")
        else:
            print("⚠️ Legacy endpoint reachable, but request had another issue.")

    except Exception as e:
        print("❌ Legacy parsing test failed:", e)

print("==== UNSTRUCTURED API CHECK ====\n")

platform_ok = test_platform_key()
legacy_dns_ok = test_legacy_dns()

if legacy_dns_ok:
    test_legacy_partition()
else:
    print("\n⚠️ Skipping actual legacy parse test because DNS failed.")
    print("This means your API key works, but direct partition endpoint is unreachable from your network.")

print("\n==== FINAL RESULT ====")
if platform_ok:
    print("✅ Your Unstructured API key is WORKING.")
else:
    print("❌ Your Unstructured API key is NOT working.")