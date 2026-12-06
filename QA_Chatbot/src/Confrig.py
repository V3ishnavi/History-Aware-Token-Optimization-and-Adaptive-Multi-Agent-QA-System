from dotenv import load_dotenv
load_dotenv()
import os
groq_api_key = os.getenv("QA_chatbot")
DB_NAME = "History"
DB_USER = "postgres"
DB_PASSWORD = "Argon2"
DB_HOST = "Localhost"
DB_PORT = 5432


