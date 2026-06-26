from flask import Flask, render_template, request, redirect, session
import base64
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import psycopg2
from werkzeug.security import generate_password_hash, check_password_hash
from collections import Counter

app = Flask(__name__)
app.secret_key = "secret_key"

# ---------------- DATABASE ----------------

conn = psycopg2.connect(
    dbname="art_db",
    user="postgres",
    password="123",
    host="localhost",
    port="5432"
)

cur = conn.cursor()

# ---------------- MODEL ----------------

styles = [
    "Abstract",
    "Expressionism",
    "Minimalism",
    "PopArt",
    "Realism"
]

model = tf.keras.models.load_model(
    "art_style_classifier.keras"
)

print("Модель успешно загружена")


# ---------------- DATABASE FUNCTIONS ----------------

def create_user(username, password):
    password_hash = generate_password_hash(password)

    try:
        cur.execute(
            """
            INSERT INTO users(username, password_hash)
            VALUES(%s, %s)
            """,
            (username, password_hash)
        )

        conn.commit()
        return True

    except Exception:
        conn.rollback()
        return False


def get_user(username):
    cur.execute(
        """
        SELECT username, password_hash, created_at
        FROM users
        WHERE username=%s
        """,
        (username,)
    )

    return cur.fetchone()


def save_history(username, style, confidence, image):
    cur.execute(
        """
        INSERT INTO history(username, style, confidence, image)
        VALUES(%s, %s, %s, %s)
        """,
        (
            username,
            style,
            confidence,
            image
        )
    )

    conn.commit()


def get_history(username, style_filter=None):

    if style_filter:
        cur.execute(
            """
            SELECT id, style, confidence, image
            FROM history
            WHERE username=%s AND style=%s
            ORDER BY id DESC
            """,
            (
                username,
                style_filter
            )
        )
    else:
        cur.execute(
            """
            SELECT id, style, confidence, image
            FROM history
            WHERE username=%s
            ORDER BY id DESC
            """,
            (username,)
        )

    return cur.fetchall()


def delete_history_item(history_id, username):
    cur.execute(
        """
        DELETE FROM history
        WHERE id=%s AND username=%s
        """,
        (
            history_id,
            username
        )
    )

    conn.commit()


def clear_history(username):
    cur.execute(
        """
        DELETE FROM history
        WHERE username=%s
        """,
        (username,)
    )

    conn.commit()


def get_profile(username):

    cur.execute(
        """
        SELECT username, created_at
        FROM users
        WHERE username=%s
        """,
        (username,)
    )

    user = cur.fetchone()

    cur.execute(
        """
        SELECT style
        FROM history
        WHERE username=%s
        """,
        (username,)
    )

    style_data = [row[0] for row in cur.fetchall()]

    total_predictions = len(style_data)

    favorite_style = "-"

    if style_data:
        favorite_style = Counter(
            style_data
        ).most_common(1)[0][0]

    return {
        "username": user[0],
        "created_at": user[1],
        "total_predictions": total_predictions,
        "favorite_style": favorite_style
    }


def confidence_color(confidence):

    if confidence >= 90:
        return "green"

    elif confidence >= 70:
        return "orange"

    return "red"


# ---------------- ROUTE ----------------

@app.route("/", methods=["GET", "POST"])
def index():

    error = ""
    success = ""

    prediction = None
    confidence = None
    confidence_class = None

    image_data = None

    probabilities = []

    selected_style = request.args.get(
        "style_filter",
        ""
    )

    # ---------------- REGISTER ----------------

    if request.method == "POST" and "register" in request.form:

        username = request.form.get(
            "reg_username"
        )

        password = request.form.get(
            "reg_password"
        )

        confirm_password = request.form.get(
            "reg_confirm_password"
        )

        if password != confirm_password:
            error = "Пароли не совпадают"

        elif create_user(
                username,
                password
        ):
            success = "Регистрация успешна"

        else:
            error = "Пользователь уже существует"

    # ---------------- LOGIN ----------------

    if request.method == "POST" and "login" in request.form:

        username = request.form.get(
            "username"
        )

        password = request.form.get(
            "password"
        )

        user = get_user(username)

        if user and check_password_hash(
                user[1],
                password
        ):
            session["logged_in"] = True
            session["username"] = username

            return redirect("/")

        else:
            error = "Неверный логин или пароль"

    # ---------------- LOGOUT ----------------

    if request.method == "POST" and "logout" in request.form:

        session.clear()

        return redirect("/")

    # ---------------- DELETE ONE ----------------

    if request.method == "POST" and "delete_history" in request.form:

        delete_history_item(
            request.form.get(
                "history_id"
            ),
            session["username"]
        )

        return redirect("/")

    # ---------------- DELETE ALL ----------------

    if request.method == "POST" and "clear_history" in request.form:

        clear_history(
            session["username"]
        )

        return redirect("/")

    # ---------------- PREDICTION ----------------

    if request.method == "POST" and "predict" in request.form:

        if not session.get(
                "logged_in"
        ):
            return redirect("/")

        file = request.files.get(
            "image"
        )

        if file:

            image_bytes = file.read()

            image_data = base64.b64encode(
                image_bytes
            ).decode(
                "utf-8"
            )

            img = Image.open(
                io.BytesIO(
                    image_bytes
                )
            ).convert(
                "RGB"
            )

            img = img.resize(
                (224, 224)
            )

            img_array = np.array(
                img
            )

            img_array = np.expand_dims(
                img_array,
                axis=0
            )

            img_array = tf.keras.applications.resnet.preprocess_input(
                img_array
            )

            predictions = model.predict(
                img_array,
                verbose=0
            )

            prediction_index = np.argmax(
                predictions
            )

            prediction = styles[
                prediction_index
            ]

            confidence = round(
                float(
                    np.max(
                        predictions
                    ) * 100
                ),
                2
            )

            confidence_class = confidence_color(
                confidence
            )

            for i, style in enumerate(styles):

                probabilities.append(
                    {
                        "style": style,
                        "probability": round(
                            float(
                                predictions[0][i]
                                * 100
                            ),
                            2
                        )
                    }
                )

            probabilities.sort(
                key=lambda x:
                x["probability"],
                reverse=True
            )

            save_history(
                session["username"],
                prediction,
                confidence,
                image_data
            )

    # ---------------- PROFILE ----------------

    user_history = []
    profile = None

    if session.get(
            "logged_in"
    ):

        username = session[
            "username"
        ]

        rows = get_history(
            username,
            selected_style
        )

        user_history = [
            {
                "id": row[0],
                "style": row[1],
                "confidence": row[2],
                "image": row[3]
            }
            for row in rows
        ]

        profile = get_profile(
            username
        )

    return render_template(
        "index.html",

        logged_in=session.get(
            "logged_in",
            False
        ),

        username=session.get(
            "username",
            ""
        ),

        error=error,
        success=success,

        prediction=prediction,
        confidence=confidence,
        confidence_class=confidence_class,

        image_data=image_data,

        probabilities=probabilities,

        user_history=user_history,

        profile=profile,

        styles=styles,

        selected_style=selected_style
    )


if __name__ == "__main__":
    app.run(
        debug=True
    )