# app.py — Your beautiful Fabric Classifier Streamlit app
# Deploy this directly to https://streamlit.io/cloud

import streamlit as st
import torch
import timm
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ------------------ CONFIG ------------------
st.set_page_config(
    page_title="Fabric Type AI",
    page_icon="t-shirt",
    layout="centered"
)

# Title
st.title("Fabric Type Detector")
st.markdown("### Upload any clothing photo → instantly know the fabric type")

# Classes
CLASSES = ['cotton', 'denim', 'leather', 'linen', 'polyester', 'silk']
idx_to_class = {i: c for i, c in enumerate(CLASSES)}

# Transform
@st.cache_resource
def get_transform():
    return A.Compose([
        A.Resize(256, 256),
        A.CenterCrop(224, 224),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

# Load model once
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model('resnet50', pretrained=False, num_classes=6)
    model_path = "best_resnet50_fabric.pth"  # ← will be uploaded with the app
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    model.to(device)
    return model, device

# Load everything
transform = get_transform()
model, device = load_model()

# Upload
uploaded_file = st.file_uploader("Choose a clothing image...", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    with st.spinner("Analyzing fabric texture..."):
        # Preprocess
        img_np = np.array(image)
        augmented = transform(image=img_np)
        input_tensor = augmented["image"].unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.softmax(output, dim=1)[0]
            confidence, pred_idx = torch.max(probs, 0)
        
        predicted = CLASSES[pred_idx.item()]
        conf_pct = confidence.item() * 100
        
        # Results
        st.success(f"**Detected Fabric: {predicted.upper()}**")
        st.metric("Confidence", f"{conf_pct:.2f}%")
        
        # Wash advice
        advice = {
            "cotton": "Warm wash • Tumble dry OK",
            "denim": "Cold wash inside out • Air dry",
            "leather": "Professional cleaning only",
            "linen": "Cold gentle wash • Air dry",
            "polyester": "Any temperature • Very durable",
            "silk": "Cold hand wash • No dryer"
        }
        st.info(f"**Washing Tip:** {advice.get(predicted, 'Wash at 30°C')}")
        
        # Beautiful bar chart
        probs_pct = (probs.cpu().numpy() * 100).round(1)
        chart_data = {cls: float(p) for cls, p in zip(CLASSES, probs_pct)}
        st.bar_chart(chart_data, use_container_width=True)

st.caption("Model trained on 500+ real fabric images • 84.47% validation accuracy")