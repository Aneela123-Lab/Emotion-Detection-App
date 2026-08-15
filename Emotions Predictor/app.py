

import streamlit as st
import joblib
import pandas as pd

#  Load Trained Model
model = joblib.load("emotion_model.pkl")      
vectorizer = joblib.load("vectorizer.pkl")    

# Streamlit UI 
st.title("💬 Emotion Detection App")
st.write("Select any text message below and detect its emotion using your trained model.")

#  Upload Dataset 
uploaded_file = st.file_uploader("📁 Upload your Text Dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("✅ Dataset uploaded successfully!")
    # st.dataframe(df.head())

    # Select text column
    text_col = st.selectbox("📝 Select the column containing text:", df.columns)

    # Dropdown for text selection
    selected_text = st.selectbox("🔽 Choose a message to analyze:", df[text_col].unique())

    if st.button("🔍 Predict Emotion"):
        # Convert text to vector
        input_vector = vectorizer.transform([selected_text])
        predicted_class = model.predict(input_vector)[0]

        # Map numeric labels to emotions
        emotion_map = {
            0: "😔 Sadness",
            1: "😊 Happiness",
            2: "😡 Anger",
            3: "😨 Fear",
            4: "😮 Surprise",
            5: "😐 Neutral"
        }

        # Get corresponding emotion
        emotion_label = emotion_map.get(predicted_class, f"🤔 Unknown ({predicted_class})")

        # Show results
        st.subheader("🧠 Prediction Result")
        st.success(f"*Detected Emotion:* {emotion_label}")
        st.write(f"*Message:* {selected_text}")

        # Optional motivational message
        if predicted_class == 0:
            st.warning("💡 Stay strong! Sad moments are temporary. 🌈")
        elif predicted_class == 1:
            st.balloons()
            st.success("🎉 Keep spreading your happiness!")
        elif predicted_class == 2:
            st.info("😤 Try calming down — a deep breath can help.")
        elif predicted_class == 3:
            st.info("😨 Don't worry, you're safe. Take it easy.")
        elif predicted_class == 4:
            st.info("😮 Wow! That must be surprising.")
        else:
            st.info("😐 Neutral mood detected. Just chill ✨")

else:
    st.info("Please upload your dataset to start emotion detection.")

#  Footer
st.markdown("---")
st.caption("Made with ❤ by *Aneela* | Emotion Detection App | Model: Logistic Regression / Multiclass ML")