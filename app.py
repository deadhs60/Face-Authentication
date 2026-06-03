import base64
import os
import cv2
import numpy as np
from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

app = Flask(__name__)
app.secret_key = "super_secure_biometric_key_1337"

DB_PATH = "./database"
if not os.path.exists(DB_PATH):
    os.makedirs(DB_PATH)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def decode_base64_image(image_b64):
    """Safely decode base64 string to an OpenCV image matrix."""
    try:
        encoded_data = image_b64.split(",")[1]
        nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


@app.route("/")
def index():
    if "username" in session:
        return redirect(url_for("dashboard"))
    return render_template("index.html")


@app.route("/register")
def register_page():
    return render_template("register.html")


@app.route("/login")
def login_page():
    if "username" in session:
        return redirect(url_for("dashboard"))
    return render_template("login.html")


@app.route("/dashboard")
def dashboard():
    if "username" not in session:
        return redirect(url_for("index"))
    return render_template("dashboard.html", name=session["username"])


@app.route("/logout")
def logout():
    session.pop("username", None)
    return redirect(url_for("index"))


@app.route("/register_user", methods=["POST"])
def register_user():
    try:
        data = request.json
        username = data.get("username")
        image_b64 = data.get("image")

        if not username or not image_b64:
            return jsonify(
                {"status": "error", "message": "Missing required fields."}
            )

        frame = decode_base64_image(image_b64)
        if frame is None or frame.size == 0:
            return jsonify(
                {"status": "error", "message": "Invalid or blank image data."}
            )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
        )

        if len(faces) == 0:
            return jsonify(
                {
                    "status": "error",
                    "message": "No face detected. Please look clearly at the camera.",
                }
            )

        # Crop, resize, and save face template
        x, y, w, h = faces[0]
        face_roi = gray[y : y + h, x : x + w]
        face_roi = cv2.resize(face_roi, (200, 200))

        cv2.imwrite(os.path.join(DB_PATH, f"{username}.jpg"), face_roi)
        return jsonify(
            {
                "status": "success",
                "message": f"Biometrics saved for {username}!",
            }
        )

    except Exception as e:
        return jsonify({"status": "error", "message": f"System error: {str(e)}"})


@app.route("/login_user", methods=["POST"])
def login_user():
    try:
        data = request.json
        image_b64 = data.get("image")

        if not image_b64:
            return jsonify(
                {"status": "error", "message": "Snapshot missing."}
            )

        frame = decode_base64_image(image_b64)
        if frame is None or frame.size == 0:
            return jsonify(
                {"status": "error", "message": "Invalid image data received."}
            )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
        )

        if len(faces) == 0:
            return jsonify(
                {"status": "error", "message": "No face detected. Scan again."}
            )

        x, y, w, h = faces[0]
        live_face = gray[y : y + h, x : x + w]
        live_face = cv2.resize(live_face, (200, 200))

        for file in os.listdir(DB_PATH):
            if file.endswith(".jpg"):
                username = file.split(".jpg")[0]
                saved_face = cv2.imread(
                    os.path.join(DB_PATH, file), cv2.IMREAD_GRAYSCALE
                )

                result = cv2.matchTemplate(
                    live_face, saved_face, cv2.TM_CCOEFF_NORMED
                )
                _, max_val, _, _ = cv2.minMaxLoc(result)

                # Matching confidence threshold (0.65 = 65% match)
                if max_val > 0.65:
                    session["username"] = username
                    return jsonify(
                        {"status": "success", "message": "Match Confirmed!"}
                    )

        return jsonify(
            {
                "status": "error",
                "message": "Biometrics mismatch. Access Denied.",
            }
        )
    except Exception as e:
        return jsonify({"status": "error", "message": f"Scan error: {str(e)}"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)