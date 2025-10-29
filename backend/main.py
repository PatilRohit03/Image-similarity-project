import io
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from skimage.transform import resize
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.models import Model

app = FastAPI(title="Image Similarity API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def load_model():
    base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    model = Model(inputs=base_model.input, outputs=base_model.output)
    return model

model = load_model()

def get_similarity_verdict(semantic, structural):
    if semantic > 75 and structural > 75:
        return "Verdict: Virtually Identical. These images are almost perfect matches in both content and appearance."
    elif semantic > 65 and structural < 50:
        return "Verdict: Conceptually Similar. The images contain similar objects or themes, but they are visually different."
    elif semantic < 40 and structural > 70:
        return "Verdict: Structurally Similar. The images share similar colors and textures, but they do not contain the same subject matter."
    elif semantic < 40 and structural < 40:
        return "Verdict: Fundamentally Different. The images do not share any significant similarities in content or appearance."
    else:
        if semantic > structural:
            return "Verdict: Leaning towards Conceptually Similar. The images have more in common with their subject matter than they do visually."
        else:
            return "Verdict: Leaning towards Structurally Similar. The images look more alike in their color and texture than they do in their subject matter."

def preprocess_image_for_dl(img):
    img = img.convert('RGB')
    img = img.resize((224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return preprocess_input(img_array)

def get_embedding(img):
    preprocessed_img = preprocess_image_for_dl(img)
    embedding = model.predict(preprocessed_img)
    return embedding.flatten()

def preprocess_image_for_ssim(img):
    img = img.convert('L')
    img = np.array(img)
    img = resize(img, (256, 256), anti_aliasing=True, preserve_range=True)
    return img

def calculate_cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    
    if norm_vec1 == 0 or norm_vec2 == 0:
        return 0.0
        
    return dot_product / (norm_vec1 * norm_vec2)

@app.post("/api/compare")
async def compare_images(file1: UploadFile = File(...), file2: UploadFile = File(...)):
    
    contents1 = await file1.read()
    contents2 = await file2.read()
    
    try:
        img1_pil = Image.open(io.BytesIO(contents1))
        img2_pil = Image.open(io.BytesIO(contents2))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file provided.")

    vec1 = get_embedding(img1_pil)
    vec2 = get_embedding(img2_pil)
    
    semantic_sim = calculate_cosine_similarity(vec1, vec2)
    
    img1_ssim = preprocess_image_for_ssim(img1_pil)
    img2_ssim = preprocess_image_for_ssim(img2_pil)
    
    structural_sim = ssim(img1_ssim, img2_ssim, data_range=img1_ssim.max() - img1_ssim.min())
    
    semantic_percentage = float(max(0, min(100, semantic_sim * 100)))
    structural_percentage = float(max(0, min(100, structural_sim * 100)))

    verdict = get_similarity_verdict(semantic_percentage, structural_percentage)

    return {
        "semantic_similarity": round(semantic_percentage, 2),
        "structural_similarity": round(structural_percentage, 2),
        "verdict": verdict
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

