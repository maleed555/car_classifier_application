# 🚗 Neon Car Image Classifier

A **neon‑styled, cyberpunk themed Streamlit web app** that uses a **Convolutional Neural Network (CNN)** to classify car images into different brands/models.
The project combines **deep learning** with a **modern neon UI** to create a portfolio‑ready AI application.

---

## ✨ Features

* ⚡ **Neon / Cyberpunk UI** with glowing cards and buttons
* 🧠 **CNN‑based image classification** using TensorFlow / Keras
* 📤 Upload car images (JPG / PNG)
* 🔮 Predicts car brand/model with confidence score
* 📊 Interactive **confidence gauge** and class probability chart
* 🏆 Displays **Top‑3 predictions**
* 🚀 Fast loading using Streamlit caching

---

## 🏷️ Supported Classes

The model currently predicts the following car classes:

* Audi
* Hyundai Creta
* Mahindra Scorpio
* Rolls Royce
* Swift
* Tata Safari
* Toyota Innova

---

## 🛠️ Tech Stack

* **Python 3.10+**
* **Streamlit** – Web application framework
* **TensorFlow / Keras** – Deep learning model
* **NumPy** – Numerical operations
* **Pillow (PIL)** – Image handling
* **Matplotlib** – Probability visualization
* **Plotly** – Interactive confidence gauge

---

## 📂 Project Structure

```
car-image-classifier/
│
├── app.py                       # Streamlit application
├── car_classifier_model.keras   # Trained CNN model
├── README.md                    # Project documentation
├── requirements.txt             # Python dependencies
└── .venv/                       # Virtual environment (local)
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository

```bash
git clone https://github.com/your-username/neon-car-image-classifier.git
cd neon-car-image-classifier
```

### 2️⃣ Create & activate virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run the Streamlit app

```bash
streamlit run app.py
```

The app will open automatically in your browser 🌐

---

## 📦 requirements.txt (example)

```txt
streamlit
tensorflow
numpy
pillow
matplotlib
plotly
```

---

## 🧪 Model Details

* Architecture: **Convolutional Neural Network (CNN)**
* Input size: **128 × 128 × 3**
* Output: **7 car classes (Softmax)**
* Model format: `.keras`

The model is loaded using `@st.cache_resource` for better performance.

---

## 🎨 UI Design

* Neon glow effects using **custom CSS**
* Slider‑style glowing cards
* Cyberpunk color palette (cyan, magenta, green)
* Designed to look **custom & human‑made**, not auto‑generated

---

## 🚀 Future Improvements

* 🔥 Grad‑CAM heatmap visualization
* 📱 Mobile‑optimized layout
* 🎥 Neon pulse animations
* ☁️ Deployment on Streamlit Cloud
* 🧠 Increase dataset & improve accuracy

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create a new branch (`feature-ui` / `feature-model`)
3. Commit your changes
4. Open a Pull Request

---

## 📜 License

This project is for **educational and portfolio purposes**.
You are free to modify and use it with proper credit.

---

## 👨‍💻 Author

**Muhammad Waleed**
AI / Machine Learning Enthusiast

If you like this project ⭐ star the repo and feel free to connect!

---

⚡ *Built with Streamlit & TensorFlow — glowing with neon vibes*
