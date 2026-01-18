from flask import Flask, render_template, request
from model.recommender import recommend_gifts

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = []

    if request.method == "POST":
        user_input = [
            request.form["occasion"],
            request.form["gender"],
            request.form["age"],
            request.form["interest"],
            request.form["budget"]
        ]

        recommendations = recommend_gifts(user_input)

    return render_template("index.html", recommendations=recommendations)

if __name__ == "__main__":
    app.run(debug=True)
