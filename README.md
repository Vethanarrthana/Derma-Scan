# DermaScan
Real-time skin condition classifier: FastAPI + ONNX Runtime + EfficientNet-B0, plain HTML/CSS/JS.

## Structure
backend/ (app.py, train.py, model/)   frontend/ (index.html, style.css, script.js, images/)

## 1. Train (required, no model is included)
1. Download the 32-class dataset with normal skin: https://data.mendeley.com/datasets/pgd42j3h5c (check its licence).
2. In Google Colab (GPU runtime), upload train.py and the unzipped data. Folder layout: dataset/<class>/images.
3. `pip install torch torchvision scikit-learn onnx` then `python train.py dataset`
4. Copy model/model.onnx and model/labels.json into backend/model/.

## 2. Run
    pip install -r backend/requirements.txt
    uvicorn app:app --app-dir backend --reload
Open http://localhost:8000

## 3. Deploy (Render)
Push to GitHub (include backend/model), New > Web Service, runtime Docker. HTTPS lets the camera work.

## Limits
Not a medical device. Accuracy is whatever train.py's test report shows. Unfamiliar conditions, poor light
and under-represented skin tones can give wrong answers. Replace images/bg.jpg to change the background.
