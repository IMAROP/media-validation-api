import os
import time
import cv2
import numpy as np
import logging
import asyncio
import gc  
import aiohttp  # Added for async image downloading

# --- HARDWARE LEVEL OPTIMIZATION ---
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from fastapi import FastAPI, Depends, HTTPException, Security, Request
from fastapi.security.api_key import APIKeyHeader
from fastapi.responses import JSONResponse
from pydantic import BaseModel, HttpUrl

# --- CONFIGURATION & LOGGING ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

API_KEY = os.environ.get("MODERATION_API_KEY", "change-this-secret-key")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)

MAX_FILE_SIZE = 10 * 1024 * 1024  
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
mp_face_detector = None 
nude_detector = None

app = FastAPI(title="Hyper-Optimized Moderation API", version="3.2")

# Pydantic schema to validate incoming JSON payloads
class ModerationRequest(BaseModel):
    url: str

@app.on_event("startup")
async def startup_event():
    global mp_face_detector, nude_detector
    logger.info("Initializing ML Models...")
    
    import mediapipe as mp
    mp_face_detection = mp.solutions.face_detection
    mp_face_detector = mp_face_detection.FaceDetection(
        model_selection=0, 
        min_detection_confidence=0.75 
    )
    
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
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = mp_face_detector.process(rgb_image)
    del rgb_image 
    
    if not results.detections:
        return 0
    return len(results.detections)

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
    payload: ModerationRequest,  # Expect JSON payload matching schema
    api_key: str = Depends(verify_api_key)
):
    client_ip = check_rate_limit(request)
    
    # Safely download image from provided Telegram file URL
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(str(payload.url), timeout=12) as response:
                if response.status != 200:
                    return JSONResponse(status_code=400, content={"approved": False, "reason": "Failed to download image from source URL"})
                
                # Check headers early to prevent large downloads
                content_length = response.headers.get('content-length')
                if content_length and int(content_length) > MAX_FILE_SIZE:
                    return JSONResponse(status_code=400, content={"approved": False, "reason": "Payload too large. Max 10MB."})
                
                contents = await response.read()
    except Exception as e:
        logger.error(f"Download Error: {e}")
        return JSONResponse(status_code=400, content={"approved": False, "reason": "Error fetching file from provided URL"})

    if len(contents) > MAX_FILE_SIZE:
        del contents
        return JSONResponse(status_code=400, content={"approved": False, "reason": "File exceeds 10MB limit"})
    
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
    del contents
    del np_arr

    if image is None:
        gc.collect()
        return JSONResponse(status_code=400, content={"approved": False, "reason": "Invalid image file data"})

    h, w = image.shape[:2]
    if max(h, w) > MAX_IMAGE_DIMENSION:
        scale = MAX_IMAGE_DIMENSION / max(h, w)
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    # Process models concurrently in threads to maintain event loop health
    face_count = await asyncio.to_thread(run_face_detection, image)
    
    if face_count == 0:
        del image
        gc.collect()
        return {"approved": False, "face_count": face_count, "nsfw_score": None, "reason": "No valid human face detected"}
    elif face_count > 2: 
        del image
        gc.collect()
        return {"approved": False, "face_count": face_count, "nsfw_score": None, "reason": f"Too many people ({face_count} faces detected)"}

    nsfw_score = await asyncio.to_thread(run_nsfw_detection, image)
    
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
    return {"status": "Hyper-Optimized API v3.2 is online."}

