# agentic/check_db.py
import os
import pymongo
import certifi
from dotenv import load_dotenv

# Force reload the .env file
load_dotenv(override=True)

uri = os.getenv("MONGODB_URI")
print("------------------------------------------------")
print(f"1. URI Loaded: {uri[:25]}... (hidden)")

# Check for common mistakes
if "<password>" in uri or "<db_username>" in uri:
    print("❌ CRITICAL ERROR: You left placeholders (<...>) in your .env file.")
    exit()

try:
    print("2. Attempting to connect...")
    # SSL Fix included
    client = pymongo.MongoClient(uri, tlsAllowInvalidCertificates=True)
    
    # This is the moment of truth
    client.admin.command('ping')
    
    print("✅ SUCCESS! Authentication accepted.")
    print("   You can now run 'streamlit run streamlit_app.py'")

except pymongo.errors.OperationFailure:
    print("\n❌ AUTHENTICATION FAILED (Error 8000)")
    print("   - Your Username is wrong OR")
    print("   - Your Password is wrong.")
    print("   - Go to Step 2 below.")

except Exception as e:
    print(f"\n❌ CONNECTION ERROR: {e}")