import math
import pickle
from pathlib import Path

from flask import Flask, render_template_string, request
from sklearn.neighbors import KNeighborsRegressor

app = Flask(__name__)

with open(Path(__file__).with_name("knnregression.pkl"), "rb") as f:
    saved = pickle.load(f)

# The saved model was trained with House_Price (the answer) as an input.
# Refit on its stored training rows without that column.
keep = [i for i, n in enumerate(saved.feature_names_in_) if n != "House_Price"]
model = KNeighborsRegressor(n_neighbors=saved.n_neighbors)
model.fit(saved._fit_X[:, keep], saved._y)

# (name, label, min, max, step, default), in the model's column order.
# Limits match the range of the training data.
FIELDS = [
    ("Square_Footage", "Living area (sq ft)", 504, 4995, 1, 2500),
    ("Num_Bedrooms", "Bedrooms", 1, 5, 1, 3),
    ("Num_Bathrooms", "Bathrooms", 1, 3, 1, 2),
    ("Year_Built", "Year built", 1950, 2022, 1, 2000),
    ("Lot_Size", "Lot size (acres)", 0.51, 4.96, 0.01, 2.5),
    ("Garage_Size", "Garage (cars)", 0, 2, 1, 1),
    ("Neighborhood_Quality", "Neighbourhood quality (1 to 10)", 1, 10, 1, 5),
]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House price estimate</title>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400&family=Manrope:wght@400;600&display=swap" rel="stylesheet">
<style>
  :root { --bg:#0f2a1f; --panel:#163a2b; --line:#2f5a45; --text:#eef3ea; --muted:#a9bfae; --leaf:#b9d8a8; }
  * { box-sizing:border-box; margin:0; }
  body { min-height:100vh; display:grid; place-items:center; padding:24px;
         background:var(--bg); color:var(--text); font:16px/1.5 Manrope, system-ui, sans-serif; }
  main { width:min(920px,100%); display:grid; grid-template-columns:1.4fr 1fr;
         background:var(--panel); border:1px solid var(--line); border-radius:14px; overflow:hidden; }
  form, aside { padding:36px; }
  h1 { font:400 2rem/1.2 Fraunces, Georgia, serif; margin-bottom:6px; }
  p { color:var(--muted); }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:18px; margin:28px 0; }
  .grid label:last-child { grid-column:1 / -1; }
  label { font-size:.85rem; color:var(--muted); }
  input { width:100%; margin-top:6px; padding:8px 0; background:none; color:var(--text);
          border:0; border-bottom:1px solid var(--line); font:inherit; font-size:1.05rem; }
  input:focus { outline:0; border-bottom:2px solid var(--leaf); }
  button { width:100%; padding:14px; border:0; border-radius:8px; background:var(--leaf);
           color:var(--bg); font:600 1rem Manrope, sans-serif; cursor:pointer; }
  button:hover { filter:brightness(1.08); }
  button:focus-visible { outline:2px solid var(--text); outline-offset:3px; }
  aside { background:#0b2118; display:flex; flex-direction:column; justify-content:center; text-align:center; }
  .price { font:400 2.8rem/1.2 Fraunces, Georgia, serif; color:var(--leaf); margin:8px 0; }
  .error { color:#f0c9a0; }
  @media (max-width:720px) { main { grid-template-columns:1fr; } form, aside { padding:24px; } }
</style>
</head>
<body>
<main>
  <form method="post" action="/#result">
    <h1>House price estimate</h1>
    <p>Describe the home to see what similar ones are worth.</p>
    <div class="grid">
      {% for name, label, lo, hi, step, default in fields %}
      <label>{{ label }}
        <input type="number" name="{{ name }}" min="{{ lo }}" max="{{ hi }}" step="{{ step }}"
               value="{{ values.get(name, default) }}" required>
      </label>
      {% endfor %}
    </div>
    <button type="submit">Estimate price</button>
  </form>
  <aside id="result" aria-live="polite">
    {% if error %}
      <p class="error">{{ error }}</p>
    {% elif price %}
      <p>Estimated price</p>
      <div class="price">{{ price }}</div>
      <p>Average of the {{ k }} most similar homes.</p>
    {% else %}
      <p>Your estimate will appear here.</p>
    {% endif %}
  </aside>
</main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    price = error = None
    if request.method == "POST":
        try:
            row = []
            for name, label, lo, hi, *_ in FIELDS:
                value = float(request.form[name])
                if not (math.isfinite(value) and lo <= value <= hi):
                    raise ValueError
                row.append(value)
            price = f"{model.predict([row])[0]:,.0f}"
        except (KeyError, ValueError):
            error = "Enter a number within the allowed range in every field."
    return render_template_string(PAGE, fields=FIELDS, values=request.form,
                                  price=price, error=error, k=model.n_neighbors)


if __name__ == "__main__":
    app.run()