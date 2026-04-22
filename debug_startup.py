import sys
import os
import time

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

log("Starting debug script...")

log("Importing numpy...")
import numpy
log("numpy imported.")

log("Importing pandas...")
import pandas
log("pandas imported.")

log("Importing networkx...")
import networkx
log("networkx imported.")

log("Importing scikit-fuzzy...")
try:
    import skfuzzy
    log("skfuzzy imported.")
except Exception as e:
    log(f"Failed to import skfuzzy: {e}")

log("Importing tensorflow (this may take a while)...")
import tensorflow
log("tensorflow imported.")

log("Importing PIL...")
from PIL import Image
log("PIL imported.")

log("Importing fastapi...")
from fastapi import FastAPI
log("fastapi imported.")

log("Importing backend.app...")
try:
    # Set up path to allow import
    sys.path.append(os.getcwd())
    from backend import app
    log("backend.app imported.")
except Exception as e:
    log(f"Failed to import backend.app: {e}")

log("Debug script completed.")
