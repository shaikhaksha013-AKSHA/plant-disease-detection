import json, numpy as np, streamlit as st, tensorflow as tf
from PIL import Image

model = tf.keras.models.load_model("plant_model.keras")
classes = json.load(open("classes.json"))

st.title("Plant Disease Detection")
file = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img)
    x = np.expand_dims(np.array(img.resize((224, 224))), 0)
    pred = model.predict(x)[0]

    if pred.max() < 0.6:
        st.warning("Model is not sure. Try a clearer leaf photo.")
    else:
        st.success(f"{classes[pred.argmax()]} ({pred.max():.1%} confidence)")

    st.write("Top 3 predictions:")
    for i in pred.argsort()[::-1][:3]:
        st.write(f"{classes[i]}: {pred[i]:.1%}")