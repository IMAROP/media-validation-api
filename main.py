import os
import time
import cv2
import numpy as np
import logging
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
RATE_LIMIT_WINDOW = 60  # Seconds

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

app = FastAPI(title="Bot Moderation API", version="1.0")

@app.on_event("startup")
async def startup_event():
    global face_cascade, nude_detector
    logger.info("Initializing lightweight ML Models to fit 512MB RAM...")
    
    # Haar Cascade for Face Detection (Ultra-lightweight)
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    # NudeNet v3 (ONNX runtime, ~7MB footprint)
    from nudenet import NudeDetector
    nude_detector = NudeDetector()
    logger.info("Models loaded successfully.")

def check_rate_limit(request: Request):
    client_ip = request.client.host
    current_time = time.time()
    
    if client_ip not in ip_records:
        ip_records[client_ip] = []
        
    # Clean up requests outside the 60-second window
    ip_records[client_ip] = [t for t in ip_records[client_ip] if current_time - t < RATE_LIMIT_WINDOW]
    
    if len(ip_records[client_ip]) >= RATE_LIMIT_REQUESTS:
        logger.warning(f"Rate limit exceeded for IP: {client_ip}")
        raise HTTPException(status_code=429, detail="Too Many Requests")
        
    ip_records[client_ip].append(current_time)
    return client_ip

def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key != API_KEY:
        logger.warning("Unauthorized access attempt blocked.")
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return api_key

@app.post("/moderate")
async def moderate_image(
    request: Request,
    file: UploadFile = File(...),
    api_key: str = Depends(verify_api_key)
):
    client_ip = check_rate_limit(request)
    
    # 1. Check File Limits
    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE:
        logger.info(f"[{client_ip}] Rejected: File too large.")
        return JSONResponse(status_code=400, content={"approved": False, "face_count": 0, "nsfw_score": None, "reason": "File exceeds 10MB limit"})
    
    # 2. Decode Image
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        logger.info(f"[{client_ip}] Rejected: Corrupted or invalid image.")
        return JSONResponse(status_code=400, content={"approved": False, "face_count": 0, "nsfw_score": None, "reason": "Invalid image file"})

    # 3. Face Detection
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    face_count = len(faces)
    
    if face_count == 0:
        logger.info(f"[{client_ip}] Rejected: No face detected.")
        return {"approved": False, "face_count": 0, "nsfw_score": None, "reason": "No face detected"}
    
    if face_count > 3:
        logger.info(f"[{client_ip}] Rejected: Too many faces ({face_count}).")
        return {"approved": False, "face_count": face_count, "nsfw_score": None, "reason": "More than 3 faces detected"}

    # 4. NSFW Detection (Only runs if face detection passes)
    detections = nude_detector.detect(image)
    max_nsfw_score = 0.0
    
    for det in detections:
        if det['class'] in NSFW_CLASSES:
            max_nsfw_score = max(max_nsfw_score, det['score'])
            
    max_nsfw_score = round(float(max_nsfw_score), 4)

    if max_nsfw_score >= NSFW_THRESHOLD:
        logger.info(f"[{client_ip}] Rejected: NSFW content detected (Score: {max_nsfw_score}).")
        return {"approved": False, "face_count": face_count, "nsfw_score": max_nsfw_score, "reason": "Explicit content detected"}

    # 5. Final Approval
    logger.info(f"[{client_ip}] Approved: Face count {face_count}, NSFW Score {max_nsfw_score}.")
    return {
        "approved": True,
        "face_count": face_count,
        "nsfw_score": max_nsfw_score,
        "reason": "Approved"
    }

@app.get("/")
def health_check():
    return {"status": "Moderation API is running."}
