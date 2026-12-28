import io, json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

BASE = Path(__file__).parent
MODEL, LABELS = BASE/"model/model.onnx", BASE/"model/labels.json"
MIN_CONF, MIN_SKIN = 0.55, 0.20
session = ort.InferenceSession(str(MODEL)) if MODEL.exists() else None
labels = json.loads(LABELS.read_text()) if LABELS.exists() else []
app = FastAPI(title="DermaScan")

def skin_ratio(img):
    a = np.array(img.resize((128,128)).convert("YCbCr"))
    y, cb, cr = a[...,0], a[...,1], a[...,2]
    return float(((y>40)&(cb>=77)&(cb<=135)&(cr>=130)&(cr<=180)).mean())

def preprocess(img):
    x = np.asarray(img.resize((224,224)), dtype=np.float32)/255
    x = (x-[0.485,0.456,0.406])/[0.229,0.224,0.225]
    return x.transpose(2,0,1)[None].astype(np.float32)

@app.get("/api/health")
def health():
    return {"model_loaded": session is not None, "classes": len(labels)}

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if session is None or not labels:
        raise HTTPException(503, "Model not found. Train it and copy model.onnx and labels.json into backend/model.")
    data = await file.read(8_000_001)
    if len(data) > 8_000_000:
        raise HTTPException(413, "Use an image under 8 MB.")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(400, "That file isn't a readable image.")
    if skin_ratio(img) < MIN_SKIN:
        return {"status":"no_skin","title":"No skin detected","top":[]}
    z = session.run(None, {session.get_inputs()[0].name: preprocess(img)})[0][0]
    p = np.exp(z-z.max()); p /= p.sum()
    top = [{"label":labels[i],"confidence":round(float(p[i]),4)} for i in p.argsort()[::-1][:3]]
    name, conf = top[0]["label"], top[0]["confidence"]
    if conf < MIN_CONF:
        return {"status":"unsure","title":"Not sure","top":top}
    if any(w in name.lower() for w in ("normal","healthy")):
        return {"status":"healthy","title":"Skin looks unaffected","top":top}
    return {"status":"disease","title":name,"top":top}

app.mount("/", StaticFiles(directory=BASE.parent/"frontend", html=True))

print("\nOpen http://localhost:8000\n", flush=True)
