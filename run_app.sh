#!/bin/bash
# Stop any running instances
pkill -f uvicorn || true
pkill -f train_skin.py || true

# Activate virtual environment
source venv/bin/activate

# Run the app
echo "Starting Smart-Care..."
uvicorn backend.app:app --host 127.0.0.1 --port 8000
