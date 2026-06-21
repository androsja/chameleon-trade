import os
from dotenv import load_dotenv

# Cargar las variables desde el archivo .env
load_dotenv()

# Credenciales de Alpaca
APCA_API_KEY_ID = os.getenv("APCA_API_KEY_ID")
APCA_API_SECRET_KEY = os.getenv("APCA_API_SECRET_KEY")
APCA_API_BASE_URL = os.getenv("APCA_API_BASE_URL", "https://paper-api.alpaca.markets")

if not APCA_API_KEY_ID or not APCA_API_SECRET_KEY:
    raise ValueError("⚠️ Las credenciales de Alpaca no están configuradas en el archivo .env")
