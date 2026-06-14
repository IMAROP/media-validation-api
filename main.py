import os
import time
import cv2
import numpy as np
import logging
import asyncio
import gc  # Added for aggressive memory management

# --- HARDWARE LEVEL OPTIMIZATION ---
# Forces the machine learning model to use exactly 1 CPU thread.
# This prevents "CPU Thrashing" and OOM crashes on Render's Free Tier.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from fastapi import FastAPI, Depends, HTTPException, Security, UploadFile, File, Request
from fastapi.security.api_key import APIKeyHeader
from fastapi.responses import JSONResponse

# --- CONFIGURATION & LOGGING ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

API_KEY = os.environ.get("MODERATION_API_KEY", "change-this-secret-key")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
RATE_LIMIT_REQUESTS = 30
RATE_LIMIT_WINDOW = 60  
MAX_IMAGE_DIMENSION = 640 

NSFW_CLASSES = {
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_EXPOSED"
}
NSFW_THRESHOLD = 0.50

# --- GLOBAL MEMORY ---
ip_records = {}
face_cascade = None
nude_detector = None

app = FastAPI(title="Hyper-Optimized Moderation API", version="3.0")

@app.on_event("startup")
async def startup_event():
    global face_cascade, nude_detector
    logger.info("Initializing ML Models...")
    
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    from nudenet import NudeDetector
    nude_detector = NudeDetector()
    logger.info("Models loaded securely. Hardware threads choked to 1.")

def check_rate_limit(request: Request):
    client_ip = request.client.host
    current_time = time.time()
    
    if client_ip not in ip_records:
        ip_records[client_ip] = []
        
    ip_records[client_ip] = [t for t in ip_records[client_ip] if current_time - t < RATE_LIMIT_WINDOW]
    
    if len(ip_records[client_ip]) >= RATE_LIMIT_REQUESTS:
        logger.warning(f"Rate limit hit for IP: {client_ip}")
        raise HTTPException(status_code=429, detail="Too Many Requests")
        
    ip_records[client_ip].append(current_time)
    return client_ip

def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return api_key

def run_face_detection(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=6, minSize=(40, 40))
    del gray # Flush RAM
    return len(faces)

def run_nsfw_detection(image):
    detections = nude_detector.detect(image)
    max_score = 0.0
    for det in detections:
        if det['class'] in NSFW_CLASSES:
            max_score = max(max_score, det['score'])
    return round(float(max_score), 4)

@app.post("/moderate")
async def moderate_image(
    request: Request,
    file: UploadFile = File(...),
    api_key: str = Depends(verify_api_key)
):
    client_ip = check_rate_limit(request)
    
    # 1. PRE-READ FILE SIZE CHECK (Protects RAM from spiking)
    content_length = request.headers.get('content-length')
    if content_length and int(content_length) > MAX_FILE_SIZE:
        return JSONResponse(status_code=400, content={"approved": False, "reason": "Payload too large. Max 10MB."})
    
    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE:
        del contents # Flush RAM
        return JSONResponse(status_code=400, content={"approved": False, "reason": "File exceeds 10MB limit"})
    
    # 2. Decode Image
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
    # Immediately delete raw byte data from memory
    del contents
    del np_arr

    if image is None:
        gc.collect()
        return JSONResponse(status_code=400, content={"approved": False, "reason": "Invalid image file"})

    # 3. Fast Downscaling
    h, w = image.shape[:2]
    if max(h, w) > MAX_IMAGE_DIMENSION:
        scale = MAX_IMAGE_DIMENSION / max(h, w)
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    # 4. Async AI Processing
    face_count = await asyncio.to_thread(run_face_detection, image)
    
    if face_count == 0 or face_count > 3:
        del image
        gc.collect() # Force OS to reclaim RAM instantly
        reason = "No face detected" if face_count == 0 else "More than 3 faces detected"
        return {"approved": False, "face_count": face_count, "nsfw_score": None, "reason": reason}

    nsfw_score = await asyncio.to_thread(run_nsfw_detection, image)
    
    # 5. Final Aggressive Cleanup
    del image
    gc.collect()

    if nsfw_score >= NSFW_THRESHOLD:
        return {"approved": False, "face_count": face_count, "nsfw_score": nsfw_score, "reason": "Explicit content detected"}

    logger.info(f"[{client_ip}] Approved | Faces: {face_count} | NSFW: {nsfw_score}")
    return {
        "approved": True,
        "face_count": face_count,
        "nsfw_score": nsfw_score,
        "reason": "Approved"
    }

@app.api_route("/", methods=["GET", "HEAD"])
def health_check():
    return {"status": "Hyper-Optimized API is online."}
