from dotenv import load_dotenv
load_dotenv()
from logger import *
from api.main import app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)