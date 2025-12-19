# agentic/auth.py - FIXED (Explicit None checks)
import os
import bcrypt
import pymongo
import certifi
from dotenv import load_dotenv

load_dotenv()

class AuthManager:
    def __init__(self):
        uri = os.getenv("MONGODB_URI")
        if not uri:
            self.users = None
        else:
            try:
                # SSL Fix included here as well
                client = pymongo.MongoClient(uri, tlsAllowInvalidCertificates=True)
                self.db = client["luna_db"]
                self.users = self.db["users"]
            except Exception as e:
                print(f"Auth DB Connection Error: {e}")
                self.users = None

    def hash_password(self, password: str) -> bytes:
        return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())

    def check_password(self, plain_password: str, hashed_password: bytes) -> bool:
        return bcrypt.checkpw(plain_password.encode('utf-8'), hashed_password)

    def register_user(self, username, password, name):
        # FIX: Check explicitly against None
        if self.users is None: 
            return False, "Database unavailable (Check .env URI)"
        
        # Check if username exists
        if self.users.find_one({"user_id": username}):
            return False, "Username already exists"

        hashed = self.hash_password(password)

        user_doc = {
            "user_id": username,
            "name": name,
            "password": hashed, 
            "logs": [],
            "chat_history": []
        }
        self.users.insert_one(user_doc)
        return True, "User created successfully"

    def login_user(self, username, password):
        # FIX: Check explicitly against None
        if self.users is None: 
            return False, "Database unavailable (Check .env URI)"

        user = self.users.find_one({"user_id": username})
        if not user: return False, "User not found"
        
        stored_hash = user.get("password")
        if not stored_hash: return False, "Invalid account data"

        if self.check_password(password, stored_hash):
            return True, user.get("name", username)
        else:
            return False, "Incorrect password"