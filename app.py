import joblib

# Step 1: Load the saved models and vectorizer

tfidf = joblib.load('tfidf_vectorizer.pkl')
clf = joblib.load('logistic_model.pkl')
label_encoder = joblib.load('label_encoder.pkl')
print("Models and vectorizer loaded successfully.")

# Step 2: Define the text cleaning function (must be the same as during training)
def clean_text(text):
    return ''.join(char.lower() for char in text if char.isalnum() or char.isspace())

# Step 3: Get text input from the user
user_input_text = input("\nEnter text for prediction: ")

# Step 4: Clean and vectorize the user's input
cleaned_input = clean_text(user_input_text)
vectorized_input = tfidf.transform([cleaned_input])

# Step 5: Make a prediction
prediction_index = clf.predict(vectorized_input)[0]

# Step 6: Decode the prediction
predicted_class_name = label_encoder.inverse_transform([prediction_index])[0]

print(f"\n--- Prediction for Your Input ---")
print(f"Your Text: \"{user_input_text}\"")
print(f"Predicted Class: {predicted_class_name}")
