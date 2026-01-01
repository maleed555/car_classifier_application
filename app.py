import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
from tensorflow.keras.preprocessing.image import img_to_array
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import base64
from io import BytesIO

# ---------- Initialize Session State ----------
if 'particles_initialized' not in st.session_state:
    st.session_state.particles_initialized = False

CLASS_NAMES = ['Audi', 'Hyundai Creta', 'Mahindra Scorpio', 'Rolls Royce', 'Swift', 'Tata Safari', 'Toyota Innova']

# ---------- Load model ----------
@st.cache_resource
def load_trained_model():
    return load_model("car_classifier_model.keras")  # updated model

def preprocess_image(image):
    image = image.resize((128, 128))
    img_array = img_to_array(image) / 255.0
    return np.expand_dims(img_array, axis=0)

def predict_car_class(model, image):
    processed_image = preprocess_image(image)
    predictions = model.predict(processed_image)
    idx = np.argmax(predictions[0])
    return CLASS_NAMES[idx], float(predictions[0][idx] * 100), predictions[0], idx

# ---------- Helper function ----------
def image_to_bytes(img):
    buf = BytesIO()
    img.save(buf, format="PNG")
    byte_im = buf.getvalue()
    return base64.b64encode(byte_im).decode()

# ---------- Page config ----------
st.set_page_config(page_title="Car Prediction App", page_icon="🚗", layout="wide")

# ---------- Particles background ----------
particles_html = """
<div id="particles-js"></div>
<style>#particles-js {position: fixed !important; top: 0 !important; left: 0 !important; width: 100vw !important; height: 100vh !important; z-index: 0 !important; pointer-events: none !important;}</style>
<script src="https://cdn.jsdelivr.net/particles.js/2.0.0/particles.min.js"></script>
<script>
function initParticles() {
    particlesJS('particles-js', {
        "particles": {"number": {"value": 110, "density": {"enable": true,"value_area": 900}},
        "color": {"value": ["#00f7ff", "#ff00d0", "#39ff14"]},
        "shape": {"type": "circle"},
        "opacity": {"value": 0.6,"random": true},
        "size": {"value": 3,"random": true},
        "line_linked": {"enable": true,"distance": 150,"color": "#00f7ff","opacity": 0.25,"width": 1},
        "move": {"enable": true,"speed": 1.8,"random": true,"out_mode": "out"}},
        "interactivity": {"events": {"onhover": {"enable": true,"mode": "repulse"},
                                     "onclick": {"enable": true,"mode": "push"}}},
        "retina_detect": true
    });
}
document.addEventListener('DOMContentLoaded', initParticles);
window.addEventListener('load', initParticles);
setInterval(function() {
    if(document.getElementById('particles-js') && !document.getElementById('particles-js').hasChildNodes()) { initParticles(); }
}, 1000);
</script>
"""
if not st.session_state.particles_initialized:
    st.components.v1.html(particles_html, height=0)
    st.session_state.particles_initialized = True

# ---------- Global CSS ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&display=swap');
html, body, #root, .stApp, [data-testid="stAppViewContainer"], .block-container {
    background: radial-gradient(circle at 10% 10%, #071022 0%, #02020a 60%) !important;
    color: #e6f7ff;
    font-family: 'Orbitron', sans-serif;
}
header, [data-testid="stToolbar"] { background: transparent !important; box-shadow: none !important; }
div[data-testid="stFileUploader"], div[data-testid="stImage"], div[data-testid="stMetric"], div[data-testid="stPlotlyChart"], div[data-testid="stExpander"] {
    background: rgba(15,15,25,0.85); border: 1px solid #00f7ff; border-radius:12px; padding:20px;
    margin-bottom:20px; box-shadow:0 0 20px rgba(0,247,255,0.6); transition: all 0.3s ease-in-out;
}
div[data-testid="stFileUploader"]:hover, div[data-testid="stImage"]:hover, div[data-testid="stMetric"]:hover, div[data-testid="stPlotlyChart"]:hover, div[data-testid="stExpander"]:hover {
    box-shadow: 0 0 30px rgba(255,0,255,0.9); transform: translateY(-3px);
}
div.stButton > button {
    background: linear-gradient(90deg,#00f7ff,#ff00ff); border:none; color:black; font-weight:bold; padding:10px 20px;
    border-radius:12px; box-shadow:0 0 20px rgba(255,0,255,0.7); transition: all 0.3s ease-in-out;
}
div.stButton > button:hover { background: linear-gradient(90deg,#ff00ff,#00f7ff); box-shadow:0 0 25px rgba(0,247,255,1); transform: scale(1.05);}
.streamlit-expanderHeader { color:#00f7ff !important; text-shadow:0 0 8px rgba(0,247,255,0.6) !important; font-weight:700 !important;}
.neon-footer {text-align:center;color:#93a7b8;padding:12px 0;margin-top:12px;}
</style>
""", unsafe_allow_html=True)

# ---------- Hero ----------
st.markdown("""
<h1 style='text-align: center; font-size: 72px; background: linear-gradient(90deg,#00f7ff,#ff00ff,#ff9900);
-webkit-background-clip: text; -webkit-text-fill-color: transparent; font-family: Orbitron, sans-serif; margin:10px 0 4px 0'>
Car Image Classifier
</h1>
""", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;font-size:20px;color:#9fb7c8;'>Upload a car image and let the AI predict the brand/model.</p>", unsafe_allow_html=True)
st.markdown("---")

# ---------- Load model ----------
with st.spinner("🔮 Loading trained model..."):
    model = load_trained_model()
if model is None:
    st.markdown("""
    <div style='background: rgba(255,0,80,0.15); border:1px solid #ff0055; border-radius:12px; padding:16px; color:#ffd6e2;
    font-size:18px; text-align:center; box-shadow:0 0 20px rgba(255,0,85,0.6);'>
    ❌ <b>Model not found</b><br>Please place <b>car_classifier_model.keras</b> in the app folder.
    </div>""", unsafe_allow_html=True)
    st.stop()
st.markdown("""
<div style='background: rgba(0,255,180,0.12); border:1px solid #00ffcc; border-radius:12px; padding:14px; color:#cafff1;
font-size:18px; text-align:center; box-shadow:0 0 20px rgba(0,255,204,0.6);'>
✅ <b>Model loaded successfully</b>
</div>
""", unsafe_allow_html=True)

# ---------- Upload block ----------
st.header("📤 Upload Image")
uploaded_file = st.file_uploader("Choose an image (jpg / png)", type=['jpg','jpeg','png'])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.markdown(f"""
    <div style='width:100%; max-width:800px; height:500px; overflow:hidden; margin:auto; border-radius:14px; border:1px solid rgba(0,255,255,0.08);'>
    <img src="data:image/png;base64,{image_to_bytes(image)}" style='width:100%; height:100%; object-fit:contain; display:block; margin:auto;'/>
    </div>
    <p style='text-align:center; margin-top:8px; font-size:18px; color:#9fb7c8; text-shadow:0 0 8px #00f7ff;'>Uploaded Image</p>
    """, unsafe_allow_html=True)

    if st.button("🚀 Classify Car"):
        with st.spinner("Analyzing image..."):
            predicted_class, confidence, all_predictions, idx = predict_car_class(model, image)

        st.header("🔮 Prediction Result")
        st.markdown(f"""
        <div style='background: rgba(0,255,180,0.12); border:1px solid #00ffcc; border-radius:12px; padding:14px; color:#cafff1;
        font-size:18px; text-align:center; box-shadow:0 0 20px rgba(0,255,204,0.6);'>
        ✅ <b>Predicted Car: {predicted_class}</b>
        </div>
        """, unsafe_allow_html=True)

        # Gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence,
            title={'text': "Confidence (%)", 'font': {'color': "#00f7ff"}},
            gauge={'axis': {'range':[0,100],'tickcolor':'#fff'},
                   'bar':{'color':'#ff00d0'},
                   'steps':[{'range':[0,50],'color':'rgba(0,255,255,0.08)'},{'range':[50,100],'color':'rgba(255,0,200,0.06)'}]},
            number={'font':{'color':'#ff00d0','size':36}}
        ))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        # Probabilities
        with st.expander("📊 View All Class Probabilities"):
            fig, ax = plt.subplots(figsize=(9,4))
            bars = ax.bar(CLASS_NAMES, all_predictions*100)
            bars[idx].set_color('#ff00d0')
            ax.set_ylabel("Confidence (%)")
            ax.set_ylim(0,100)
            ax.set_title("Class probabilities")
            ax.tick_params(axis="x", rotation=30)
            plt.tight_layout()
            st.pyplot(fig)

        # Top 3
        st.header("🏆 Top 3 Predictions")
        top_idx = np.argsort(all_predictions)[::-1][:3]
        top3_html = '<div data-testid="stExpander" style="font-size:22px; padding:20px;">'
        for i,j in enumerate(top_idx,start=1):
            top3_html += f"<p><b>{i}. {CLASS_NAMES[j]}</b> — {all_predictions[j]*100:.2f}%</p>"
        top3_html += '</div>'
        st.markdown(top3_html, unsafe_allow_html=True)

# ---------- Footer ----------
st.markdown("<div style='height:120px;'></div>", unsafe_allow_html=True)
st.markdown("---")
st.markdown("""<div class='neon-footer'>🚀 Built with <b style="color:#00f7ff;">Streamlit</b> & <b style="color:#ff00ff;">TensorFlow</b> <br>🧠 Model trained using <b>CNN</b></div>""", unsafe_allow_html=True)  