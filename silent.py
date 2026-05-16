import cv2
import numpy as np
import os
import pickle
from sklearn.ensemble import RandomForestClassifier
import pyttsx3

DATA_PATH = "data"

engine = pyttsx3.init()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# -------------------------------
# FEATURE EXTRACTION
# -------------------------------
def extract_mouth(frame, face):
    x, y, w, h = face
    mouth = frame[y + int(h*0.6):y + h, x:x + w]
    mouth = cv2.resize(mouth, (50, 30))
    gray = cv2.cvtColor(mouth, cv2.COLOR_BGR2GRAY)
    return gray.flatten()

# -------------------------------
# ADD DATA
# -------------------------------
def add_word():
    word = input("Enter word: ")
    samples = int(input("Samples (30-50): "))

    os.makedirs(f"{DATA_PATH}/{word}", exist_ok=True)

    cap = cv2.VideoCapture(0)
    count = 0

    while count < samples:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for face in faces:
            features = extract_mouth(frame, face)
            np.save(f"{DATA_PATH}/{word}/{count}.npy", features)
            count += 1

            cv2.putText(frame, f"{word}: {count}/{samples}",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow("Recording", frame)

        if cv2.waitKey(80) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# -------------------------------
# TRAIN MODEL
# -------------------------------
def train():
    X, y = [], []

    for word in os.listdir(DATA_PATH):
        for file in os.listdir(f"{DATA_PATH}/{word}"):
            data = np.load(f"{DATA_PATH}/{word}/{file}")
            motion = np.zeros_like(data)
            data = np.concatenate([data, motion])

            X.append(data)
            y.append(word)

    model = RandomForestClassifier(n_estimators=200)
    model.fit(X, y)

    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)

    print("Model trained!")

# -------------------------------
# PREDICT WITH VOICE + ACCURACY
# -------------------------------
def predict():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)

    cap = cv2.VideoCapture(0)

    prev_features = None
    movement_threshold = 2000

    last_spoken = ""
    correct = 0
    total = 0

    print("Enter expected word (for accuracy test) or press Enter to skip:")
    expected = input().strip()

    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        display_text = "No speech"

        for face in faces:
            features = extract_mouth(frame, face)

            if prev_features is not None:
                motion = np.sum(np.abs(features - prev_features))

                if motion > movement_threshold:
                    combined = np.concatenate([features, np.zeros_like(features)])
                    probs = model.predict_proba([combined])[0]

                    idx = np.argmax(probs)
                    word = model.classes_[idx]
                    confidence = probs[idx]

                    display_text = f"{word} ({round(confidence,2)})"

                    # Voice output (only if new word)
                    if word != last_spoken:
                        engine.say(word)
                        engine.runAndWait()
                        last_spoken = word

                    # Accuracy tracking
                    if expected:
                        total += 1
                        if word == expected:
                            correct += 1

            prev_features = features

        # Accuracy %
        acc = (correct / total * 100) if total > 0 else 0

        cv2.putText(frame, display_text,
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.putText(frame, f"Accuracy: {round(acc,1)}%",
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

        cv2.putText(frame, "Press Q to exit",
                    (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        cv2.imshow("Silent Speech System", frame)

        if cv2.waitKey(60) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# -------------------------------
# MENU
# -------------------------------
print("\n===== Silent Speech System =====")
print("1. Add Word")
print("2. Train Model")
print("3. Predict (Voice + Accuracy)")

choice = input("Enter choice: ")

if choice == "1":
    add_word()
elif choice == "2":
    train()
elif choice == "3":
    predict()