import streamlit as st
import pickle

# load model
with open('emotion_model.pkl', 'rb') as file:
    model = pickle.load(file)

# load vectorizer
with open('vectorizer.pkl', 'rb') as file:
    vectorizer = pickle.load(file)

# load emotion mapping
with open('emotion_mapping.pkl', 'rb') as file:
    emotion_mapping = pickle.load(file)

# reverse mapping
reverse_mapping = {
    v: k for k, v in emotion_mapping.items()
}

st.title("Emotion Detection App")

user_text = st.text_area(
    "Enter Text"
)

if st.button("Predict Emotion"):

    if user_text.strip() != "":

        text_vector = vectorizer.transform(
            [user_text]
        )

        prediction = model.predict(
            text_vector
        )[0]

        emotion = reverse_mapping[
            prediction
        ]

        st.success(
            f"Predicted Emotion: {emotion}"
        )

    else:

        st.warning(
            "Please enter some text."
        )