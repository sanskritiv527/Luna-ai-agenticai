import os
from dotenv import load_dotenv
from groq import Groq

print("--- DEBUGGING ---")

# FIX: override=True forces Python to use the .env file, ignoring old system variables
load_result = load_dotenv(override=True) 
print(f"Did .env load? {load_result}")

# 2. Check key
api_key = os.getenv("GROQ_API_KEY")
provider = os.getenv("LLM_PROVIDER")

if api_key:
    # Let's print the last 3 chars to confirm it matches your file (jpc)
    print(f"API Key found: ...{api_key[-3:]}")
else:
    print("❌ ERROR: API Key is None.")

print(f"Provider set to: {provider}")

# 3. Try a real request
if api_key and api_key.startswith("gsk_"):
    try:
        print("\nAttempting to contact Groq...")
        client = Groq(api_key=api_key)
        # NOTE: llama3-8b-8192 works, but is older. 
        # If this fails, we will switch to 'llama-3.3-70b-versatile'
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile", 
            messages=[{"role": "user", "content": "Say 'Connection Successful'"}],
        )
        print(f"✅ SUCCESS: {completion.choices[0].message.content}")
    except Exception as e:
        print(f"❌ CONNECTION FAILED: {e}")
else:
    print("❌ Key format invalid (Must start with 'gsk_')")