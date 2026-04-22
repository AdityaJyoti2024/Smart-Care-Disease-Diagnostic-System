from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
import os
import sys

# Add parent directory to path to import config
# Should point to Smart-Care root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
from backend.api import router as api_router
from backend.config import BASE_DIR as CONFIG_BASE_DIR

app = FastAPI(title="Smart-Care Diagnostic System")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Static Files
static_dir = os.path.join(BASE_DIR, "frontend", "static")
uploads_dir = os.path.join(BASE_DIR, "data", "uploads")
os.makedirs(static_dir, exist_ok=True)
os.makedirs(uploads_dir, exist_ok=True)

app.mount("/static", StaticFiles(directory=static_dir), name="static")
app.mount("/uploads", StaticFiles(directory=uploads_dir), name="uploads")

# Templates
templates_dir = os.path.join(BASE_DIR, "frontend", "templates")
templates = Jinja2Templates(directory=templates_dir)

# Include API Router
app.include_router(api_router, prefix="/api")

@app.on_event("startup")
async def startup_event():
    print("Application Startup: Loading models...")
    from backend.api import load_models
    load_models()
    print("Application Startup: Models loaded.")

@app.get("/")
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app:app", host="0.0.0.0", port=8000, reload=True)
