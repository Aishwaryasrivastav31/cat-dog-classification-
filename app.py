import streamlit as st
from ultralytics import YOLO
from PIL import Image

st.title("Cat vs Dog Classifier")

file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg", "webp"])

@st.cache_resource
def load_model():
    # IMPORTANT: point to the .pt file, not the folder!
    return YOLO("C:/Users/AISHWARYA/Desktop/yolo/train3/weights/best.pt")

model = load_model()

if file is not None:
    try:
        img = Image.open(file)
        st.image(img, caption="Uploaded Image", use_column_width=True)

        if st.button("Run Classification"):
            with st.spinner("Classifying..."):
                # For classification models, PIL Image works directly
                results = model.predict(img, verbose=False)

                if len(results[0].probs) > 0:  # classification results
                    probs = results[0].probs.data.cpu().numpy()
                    top_idx = probs.argmax()
                    top_conf = probs[top_idx]
                    label = model.names[top_idx]

                    st.success(f"Predicted: **{label}**")
                    st.write(f"Confidence: **{top_conf:.3f}**")

                    # Optional: show all class probabilities
                    st.write("All probabilities:")
                    for i, (cls, prob) in enumerate(zip(model.names.values(), probs)):
                        st.write(f"{cls}: {prob:.4f}")
                else:
                    st.warning("No classification result returned.")
    except Exception as e:
        st.error(f"Error during processing: {e}")