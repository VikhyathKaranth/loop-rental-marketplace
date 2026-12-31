from flask import Flask, jsonify, request, render_template_string, send_from_directory, send_file
from werkzeug.utils import secure_filename
import base64
import io
import json
import os
import re
import time
import uuid
from datetime import datetime, timedelta

import requests
from markupsafe import escape
from PIL import Image, ImageOps


app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
if not os.environ.get("DATABASE_URL"):
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.json")


# With DATABASE_URL set, data lives in PostgreSQL. Without it, in data.json.
DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()


def db():
    import psycopg
    return psycopg.connect(DATABASE_URL)


def load_data():
    if DATABASE_URL:
        with db() as conn:
            for table in ("listings", "bookings"):
                conn.execute(f"CREATE TABLE IF NOT EXISTS {table} "
                             "(seq BIGSERIAL, id TEXT PRIMARY KEY, data JSONB NOT NULL)")
            conn.execute("CREATE TABLE IF NOT EXISTS images "
                         "(name TEXT PRIMARY KEY, data BYTEA NOT NULL)")
            saved_listings = conn.execute("SELECT data FROM listings ORDER BY seq DESC").fetchall()
            saved_bookings = conn.execute("SELECT data FROM bookings ORDER BY seq").fetchall()
        return [row[0] for row in saved_listings], [row[0] for row in saved_bookings]
    if not os.path.exists(DATA_FILE):
        return [], []
    with open(DATA_FILE, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("listings", []), data.get("bookings", [])


listings, bookings = load_data()
user_history = []


@app.before_request
def refresh_data():
    if DATABASE_URL and request.path.startswith("/api/"):
        listings[:], bookings[:] = load_data()


def save_record(table, record):
    # Call after adding the record to its list.
    if DATABASE_URL:
        with db() as conn:
            conn.execute(f"INSERT INTO {table} (id, data) VALUES (%s, %s)",
                         (record["id"], json.dumps(record)))
        return
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump({"listings": listings, "bookings": bookings}, f, indent=2)


def save_image(image, filename):
    if DATABASE_URL:
        with db() as conn:
            conn.execute("INSERT INTO images (name, data) VALUES (%s, %s)", (filename, image.read()))
    else:
        image.save(os.path.join(app.config["UPLOAD_FOLDER"], filename))


LOCATION_CURRENCIES = {
    "united kingdom": ("GBP", "£"),
    " uk": ("GBP", "£"),
    "london": ("GBP", "£"),
    "india": ("INR", "₹"),
    "mumbai": ("INR", "₹"),
    "delhi": ("INR", "₹"),
    "bangalore": ("INR", "₹"),
    "bengaluru": ("INR", "₹"),
    "germany": ("EUR", "€"),
    "berlin": ("EUR", "€"),
    "france": ("EUR", "€"),
    "paris": ("EUR", "€"),
    "eu": ("EUR", "€"),
    "japan": ("JPY", "¥"),
    "tokyo": ("JPY", "¥"),
    "uae": ("AED", "د.إ"),
    "dubai": ("AED", "د.إ"),
    "australia": ("AUD", "A$"),
    "sydney": ("AUD", "A$"),
    "canada": ("CAD", "C$"),
    "toronto": ("CAD", "C$"),
}


def location_currency(location):
    text = (location or "").lower()
    for clue, currency in LOCATION_CURRENCIES.items():
        if clue in text:
            return currency
    return ("USD", "$")


def add_currency(item):
    code, symbol = location_currency(item["location"])
    enriched = dict(item)
    enriched["currency_code"] = code
    enriched["currency_symbol"] = symbol
    return enriched


STOPWORDS = set("""a an the i me my we you is are am be to for of in on at and or with from
need want looking find show search rent rental rentals item items some any can please get
hire under below less than per day week weekend trip cheap budget available compare near""".split())


def words(text):
    # Lower-case words with a simple plural ending removed.
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in re.findall(r"[^\W_]+", text.lower())]


def semantic_search(query):
    query = (query or "").lower().strip()
    if not query:
        return listings

    price_match = re.search(r"(?:under|below|less than)\s*(?:rs\.?|[$₹£€])?\s*(\d+)", query)
    max_price = int(price_match.group(1)) if price_match else None
    if price_match:
        query = query.replace(price_match.group(0), " ")
    terms = [w for w in words(query) if w not in STOPWORDS]

    scored = []
    for item in listings:
        if max_price is not None and item["price"] > max_price:
            continue
        fields = [
            (4, words(item["title"])),
            (3, words(" ".join(item["keywords"]) + " " + item["category"])),
            (1, words(item["description"] + " " + item["location"])),
        ]
        score = sum(
            max((weight for weight, found in fields
                 if any(w == t or (len(t) > 2 and w.startswith(t)) for w in found)), default=0)
            for t in terms
        )
        if score or not terms:
            scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored]


CATEGORIES = ["Cameras", "Electronics", "Sports", "Furniture", "Tools", "Vehicles"]


def analyze_photo(stream, location):
    # Shrink the photo so large phone pictures stay within the API's size limit.
    picture = ImageOps.exif_transpose(Image.open(stream)).convert("RGB")
    picture.thumbnail((1568, 1568))
    buffer = io.BytesIO()
    picture.save(buffer, "JPEG", quality=85)

    currency = location_currency(location)[0] if location else None
    price_rule = (
        f"a fair daily rental price as a whole number in {currency} for {location!r}"
        if currency else "null"
    )
    prompt = (
        "This photo is for a peer-to-peer rental listing. Describe only what you can see; "
        "name a brand or model only if it is clearly identifiable. Reply with JSON only, "
        f"with these keys: title, category (one of {CATEGORIES}), description (2 sentences), "
        f"keywords (5 to 10 search words including common synonyms), suggested_price ({price_rule})."
    )
    body = {
        "contents": [{"parts": [
            {"inline_data": {"mime_type": "image/jpeg",
                             "data": base64.b64encode(buffer.getvalue()).decode()}},
            {"text": prompt},
        ]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    return ask_gemini(body)


# Tried in order, so a busy or unavailable model does not stop the upload.
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.1-flash-lite"]


def gemini_key():
    # Remove spaces or quotes picked up while copying the key.
    return os.environ.get("GEMINI_API_KEY", "").strip().strip("\"'“”‘’ ")


def ask_gemini(body):
    for attempt in range(2):
        for model in GEMINI_MODELS:
            try:
                response = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"x-goog-api-key": gemini_key()},
                    json=body,
                    timeout=20,
                )
                if response.status_code in (400, 401, 403):
                    app.logger.error("Gemini rejected the request: %s", response.text)
                    raise RuntimeError("Gemini rejected the request. Check your API key.")
                response.raise_for_status()
                parts = response.json()["candidates"][0]["content"]["parts"]
                text = "".join(part.get("text", "") for part in parts)
                return json.loads(text[text.index("{"):text.rindex("}") + 1])
            except (requests.RequestException, KeyError, IndexError, ValueError) as error:
                app.logger.warning("%s failed: %s", model, error)
        if attempt == 0:
            time.sleep(2)
    raise RuntimeError("The AI is busy or unreachable. Try again shortly, or type the details yourself.")


PAGE = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Loop — Rent anything. Own less.</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@700;800&display=swap" rel="stylesheet">
  <style>
    :root { --ink:#17211a; --green:#b9d33d; --green-dark:#91a82b; --cream:#f5f4ed; --line:#dfe3d7; --muted:#6f766c; --white:#fff; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:"DM Sans",sans-serif; color:var(--ink); background:var(--cream); }
    button,input,select,textarea { font:inherit; }
    button { cursor:pointer; }
    .nav { height:76px; display:flex; align-items:center; justify-content:space-between; max-width:1180px; margin:auto; padding:0 24px; }
    .brand { display:flex; align-items:center; gap:10px; font-family:"Manrope"; font-size:23px; font-weight:800; }
    .brand-mark { width:34px;height:34px;border-radius:50%; background:var(--ink); color:var(--green); display:grid;place-items:center; font-size:20px; transform:rotate(-12deg); }
    .nav-actions { display:flex; align-items:center; gap:10px; }
    .nav-link { border:0;background:transparent;padding:10px 12px;font-weight:600;color:var(--ink); }
    .btn { border:0;border-radius:12px;padding:12px 18px;font-weight:700; }
    .btn-dark { background:var(--ink);color:white; }
    .btn-green { background:var(--green);color:var(--ink); }
    .hero { max-width:1180px; margin:0 auto; padding:58px 24px 48px; display:grid; grid-template-columns:1.12fr .88fr; align-items:center; gap:48px; }
    .eyebrow { color:#66724c; text-transform:uppercase; letter-spacing:.14em; font-size:12px;font-weight:800;margin-bottom:16px; }
    h1 { font-family:"Manrope"; font-size:68px; line-height:.98; letter-spacing:-.055em; margin:0 0 22px; max-width:700px; }
    h1 em { font-style:normal;color:var(--green-dark); }
    .subtitle { color:var(--muted);font-size:18px;line-height:1.55;max-width:560px;margin:0 0 30px; }
    .search-wrap { background:white;border:1px solid var(--line);border-radius:16px;display:flex;padding:7px;box-shadow:0 12px 40px rgba(31,48,34,.08); }
    .search-wrap input { border:0;outline:0;flex:1;padding:15px 16px;font-size:16px;min-width:0; }
    .search-wrap button { width:48px;height:48px;border:0;border-radius:11px;background:var(--ink);color:white;font-size:20px; }
    .hero-art { height:430px; position:relative; border-radius:220px 220px 22px 22px; overflow:hidden; background:#dfe8bb; }
    .hero-art img { width:100%;height:100%;object-fit:cover; }
    .float-card { position:absolute;left:-26px;bottom:30px;background:white;border-radius:14px;padding:12px 14px;box-shadow:0 12px 30px rgba(20,30,22,.14);display:flex;gap:10px;align-items:center;font-size:13px;font-weight:700; }
    .float-card i { width:38px;height:38px;border-radius:10px;background:var(--green);display:grid;place-items:center;font-style:normal; }
    .main { background:white;border-top:1px solid var(--line);padding:52px 24px 80px; }
    .section { max-width:1180px;margin:auto; }
    .section-head { display:flex;justify-content:space-between;align:end;margin-bottom:22px; }
    .section-head h2 { font-family:"Manrope";font-size:34px;letter-spacing:-.03em;margin:0; }
    .section-head p { color:var(--muted);margin:6px 0 0; }
    .see-all { border:0;background:transparent;font-weight:700;border-bottom:1px solid var(--ink);padding:4px 0; }
    .filters { display:flex;gap:8px;margin-bottom:24px;overflow-x:auto;padding-bottom:4px; }
    .chip { border:1px solid var(--line);background:white;border-radius:999px;padding:9px 15px;white-space:nowrap;font-weight:600; }
    .chip.active { background:var(--ink);color:white;border-color:var(--ink); }
    .grid { display:grid;grid-template-columns:repeat(4,1fr);gap:18px; }
    .card { border:1px solid var(--line);border-radius:16px;overflow:hidden;background:white;transition:.2s;cursor:pointer; }
    .card:hover { transform:translateY(-4px);box-shadow:0 16px 35px rgba(28,44,32,.10); }
    .card-img { height:210px;position:relative;overflow:hidden;background:#e7eadf; }
    .card-img img { width:100%;height:100%;object-fit:cover; }
    .heart { position:absolute;right:10px;top:10px;width:34px;height:34px;border-radius:50%;border:0;background:white;display:grid;place-items:center;font-size:17px; }
    .card-body { padding:14px; }
    .card-meta { display:flex;justify-content:space-between;gap:8px;align-items:start; }
    .card-title { font-weight:700;line-height:1.25;min-height:40px; }
    .rating { font-size:13px;white-space:nowrap; }
    .location { color:var(--muted);font-size:13px;margin:6px 0 12px; }
    .price { font-size:18px;font-weight:800; }
    .price span { color:var(--muted);font-size:13px;font-weight:400; }
    .assistant { position:fixed;right:24px;bottom:24px;width:56px;height:56px;border-radius:50%;border:0;background:var(--ink);color:white;font-size:23px;box-shadow:0 10px 30px rgba(23,33,26,.28);z-index:20; }
    .chat-panel { position:fixed;right:24px;bottom:92px;width:380px;height:530px;background:white;border:1px solid var(--line);border-radius:18px;box-shadow:0 20px 60px rgba(23,33,26,.18);z-index:21;display:none;flex-direction:column;overflow:hidden; }
    .chat-panel.open { display:flex; }
    .chat-head { padding:16px 18px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:center;font-weight:800; }
    .chat-head span { display:flex;align-items:center;gap:8px; }
    .live-dot { width:9px;height:9px;border-radius:50%;background:#79bd58; }
    .chat-head button { border:0;background:transparent;font-size:20px; }
    .chat-messages { flex:1;padding:16px;overflow:auto;background:#fafbf7; }
    .bubble { max-width:84%;padding:11px 13px;border-radius:13px;margin-bottom:10px;font-size:14px;line-height:1.4; }
    .bubble.bot { background:white;border:1px solid var(--line); }
    .bubble.user { background:var(--ink);color:white;margin-left:auto; }
    .chat-input { display:flex;padding:10px;border-top:1px solid var(--line);gap:8px; }
    .chat-input input { flex:1;border:1px solid var(--line);border-radius:10px;padding:10px 12px;outline:0; }
    .chat-input button { border:0;border-radius:9px;background:var(--green);width:42px;font-weight:800; }
    .modal { display:none;position:fixed;inset:0;background:rgba(18,24,20,.48);z-index:30;align-items:center;justify-content:center;padding:20px; }
    .modal.open { display:flex; }
    .modal-card { background:white;border-radius:20px;width:min(760px,100%);max-height:90vh;overflow:auto;padding:24px; }
    .modal-head { display:flex;justify-content:space-between;align-items:center;margin-bottom:18px; }
    .modal-head h3 { font-family:"Manrope";font-size:24px;margin:0; }
    .modal-head button { border:0;background:#eef0e8;border-radius:50%;width:34px;height:34px;font-size:18px; }
    .auth-card { width:min(420px,100%); }
    .auth-tabs { display:flex;gap:8px;margin-bottom:18px; }
    .auth-tabs button { flex:1;border:1px solid var(--line);background:white;border-radius:10px;padding:10px;font-weight:700; }
    .auth-tabs button.active { background:var(--ink);color:white;border-color:var(--ink); }
    .auth-form { display:grid;gap:12px; }
    .auth-form label { display:grid;gap:7px;font-size:13px;font-weight:700; }
    .auth-form input { border:1px solid var(--line);border-radius:10px;padding:12px;outline:0; }
    .detail-layout { display:grid;grid-template-columns:1.1fr .9fr;gap:24px; }
    .detail-layout img { width:100%;height:390px;object-fit:cover;border-radius:14px; }
    .detail-info h3 { font-family:"Manrope";font-size:30px;letter-spacing:-.03em;margin:6px 0 10px; }
    .detail-description { color:var(--muted);line-height:1.55; }
    .detail-meta { display:flex;justify-content:space-between;border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:14px 0;margin:16px 0; }
    .detail-owner { font-size:13px;color:var(--muted); }
    .detail-owner strong { color:var(--ink); }
    .detail-actions { display:grid;gap:9px; }
    .detail-actions input { width:100%;border:1px solid var(--line);border-radius:10px;padding:11px; }
    .checkout-form,.my-listings { display:grid;gap:14px; }
    .checkout-form label { display:grid;gap:7px;font-size:13px;font-weight:700; }
    .checkout-form input,.checkout-form textarea { width:100%;border:1px solid var(--line);border-radius:10px;padding:11px;outline:0; }
    .checkout-form textarea { min-height:70px;resize:vertical; }
    .payment-options { display:grid;grid-template-columns:1fr 1fr;gap:10px; }
    .payment-option { border:1.5px solid var(--line);border-radius:12px;padding:12px;display:flex;gap:9px;align-items:center;font-size:14px;cursor:pointer; }
    .payment-option.selected { border-color:var(--ink);background:#f6f8ed; }
    .card-fields { display:grid;grid-template-columns:1fr 1fr;gap:10px; }
    .card-fields label { display:grid;gap:7px;font-size:13px;font-weight:700; }
    .listing-row { display:grid;grid-template-columns:68px 1fr auto;gap:12px;align-items:center;border:1px solid var(--line);border-radius:12px;padding:10px; }
    .listing-row img { width:68px;height:68px;object-fit:cover;border-radius:8px; }
    .listing-row strong { display:block;margin-bottom:4px; }
    .listing-row span { color:var(--muted);font-size:13px; }
    .list-form { display:grid;grid-template-columns:1fr 1fr;gap:14px; }
    .list-form label { font-size:13px;font-weight:700;display:grid;gap:7px; }
    .list-form input,.list-form select,.list-form textarea { width:100%;border:1px solid var(--line);border-radius:10px;padding:11px;outline:0;background:white; }
    .list-form textarea { min-height:95px;resize:vertical; }
    .full { grid-column:1/-1; }
    .upload-box { border:1.5px dashed #b9c0b0;border-radius:12px;padding:16px;text-align:center;background:#fafbf7; }
    .ai-row { display:flex;align-items:center;gap:8px;color:#66724c;font-size:12px;margin-top:4px; }
    .toast { position:fixed;left:50%;bottom:-80px;transform:translateX(-50%);background:var(--ink);color:white;padding:12px 18px;border-radius:10px;z-index:40;transition:.3s; }
    .toast.show { bottom:24px; }
    @media(max-width:900px) { .hero{grid-template-columns:1fr}.hero-art{display:none}h1{font-size:52px}.grid{grid-template-columns:repeat(2,1fr)} }
    @media(max-width:560px) { .nav-actions .btn{padding:10px 12px}.nav-link{padding:8px 4px;font-size:14px}.hero{padding-top:36px}h1{font-size:42px}.grid{grid-template-columns:1fr}.chat-panel{right:10px;left:10px;width:auto}.list-form{grid-template-columns:1fr}.full{grid-column:auto}.nav{padding:0 16px}.hero,.main{padding-left:16px;padding-right:16px}.section-head h2{font-size:28px}.detail-layout{grid-template-columns:1fr}.detail-layout img{height:260px} }
  </style>
</head>
<body>
  <nav class="nav">
    <div class="brand"><div class="brand-mark">↻</div> loop</div>
    <div class="nav-actions">
      <button class="nav-link" id="myListingsNav" onclick="openMyListings()">My listings</button>
      <button class="nav-link" id="authNav" onclick="openAuth()">Log in</button>
      <button class="btn btn-dark" onclick="requireAuth('seller')">List an item</button>
    </div>
  </nav>

  <section class="hero">
    <div>
      <div class="eyebrow">The sharing economy, simplified</div>
      <h1>Rent it. Use it. <em>Return it.</em></h1>
      <p class="subtitle">Discover useful things nearby, or turn the things you own into extra income.</p>
      <form class="search-wrap" onsubmit="runSearch(event)">
        <input id="searchInput" placeholder="Try 'a camera for a weekend trip'" autocomplete="off">
        <button type="submit" aria-label="Search">⌕</button>
      </form>
    </div>
    <div class="hero-art">
      <img src="https://images.unsplash.com/photo-1529156069898-49953e39b3ac?auto=format&fit=crop&w=900&q=90" alt="Friends enjoying an outdoor rental">
      <div class="float-card"><i>✦</i><div>AI match<br><strong>98% relevant</strong></div></div>
    </div>
  </section>

  <main class="main">
    <section class="section">
      <div class="section-head">
        <div><h2>Discover nearby</h2><p id="resultCount">Popular rentals in your area</p></div>
        <button class="see-all" onclick="loadListings()">View all</button>
      </div>
      <div class="filters" id="filters">
        <button class="chip active" data-category="">All items</button>
        <button class="chip" data-category="Cameras">Cameras</button>
        <button class="chip" data-category="Electronics">Electronics</button>
        <button class="chip" data-category="Sports">Sports</button>
        <button class="chip" data-category="Furniture">Furniture</button>
      </div>
      <div class="grid" id="listingGrid"></div>
    </section>
  </main>

  <button class="assistant" onclick="toggleChat()" aria-label="Open AI assistant">✦</button>
  <aside class="chat-panel" id="chatPanel">
    <div class="chat-head"><span><i class="live-dot"></i> Loop AI Assistant</span><button onclick="toggleChat()">×</button></div>
    <div class="chat-messages" id="chatMessages">
      <div class="bubble bot">Hi! Tell me what you need, when you need it, and your budget. I’ll search real listings for you.</div>
    </div>
    <form class="chat-input" onsubmit="sendChat(event)">
      <input id="chatInput" placeholder="Ask about rentals..." autocomplete="off">
      <button type="submit">➤</button>
    </form>
  </aside>

  <div class="modal" id="listModal">
    <div class="modal-card">
      <div class="modal-head"><h3>List a rental</h3><button onclick="closeModal()">×</button></div>
      <form class="list-form" onsubmit="submitListing(event)">
        <label class="full">Item photo
          <div class="upload-box"><input type="file" id="photo" accept="image/*" onchange="analyzePhoto()"></div>
        </label>
        <label>Title<input id="itemTitle" placeholder="e.g. Sony A7 camera" required></label>
        <label>Category<select id="itemCategory"><option>Cameras</option><option>Electronics</option><option>Sports</option><option>Furniture</option><option>Tools</option><option>Vehicles</option></select></label>
        <label class="full">Description<textarea id="itemDescription" placeholder="Describe condition, included accessories and pickup details"></textarea></label>
        <label>Location<input id="itemLocation" placeholder="City, State" required></label>
        <label>Daily price<input id="itemPrice" type="number" min="1" required></label>
        <div class="full ai-row"><span>✦</span><span id="aiStatus">Upload a photo to use AI title, description and price suggestions</span></div>
        <button class="btn btn-green full" type="submit">Publish listing</button>
      </form>
    </div>
  </div>
  <div class="modal" id="detailModal">
    <div class="modal-card" id="detailContent"></div>
  </div>
  <div class="modal" id="checkoutModal">
    <div class="modal-card auth-card">
      <div class="modal-head"><h3>Complete your booking</h3><button onclick="closeCheckout()">×</button></div>
      <form class="checkout-form" onsubmit="submitBooking(event)">
        <label>Delivery address<textarea id="deliveryAddress" placeholder="House number, street, city, postal code" required></textarea></label>
        <label>Rental start date<input type="date" id="checkoutDate" onchange="updateTotal()" required></label>
        <label>Rental end date<input type="date" id="checkoutEndDate" onchange="updateTotal()" required></label>
        <div id="rentalTotal" style="font-weight:700"></div>
        <div>
          <div style="font-size:13px;font-weight:700;margin-bottom:8px">Payment option</div>
          <div class="payment-options">
            <label class="payment-option selected"><input type="radio" name="payment" value="delivery" checked onchange="toggleCardFields()"> Pay after delivery</label>
            <label class="payment-option"><input type="radio" name="payment" value="card" onchange="toggleCardFields()"> Pay upfront</label>
          </div>
        </div>
        <div id="cardFields" class="card-fields" style="display:none">
          <label>Card number<input id="cardNumber" inputmode="numeric" maxlength="19" placeholder="4242 4242 4242 4242"></label>
          <label>Expiry / CVC<input id="cardExpiry" maxlength="7" placeholder="MM/YY CVC"></label>
        </div>
        <button class="btn btn-green" type="submit">Confirm booking</button>
      </form>
    </div>
  </div>
  <div class="modal" id="myListingsModal">
    <div class="modal-card">
      <div class="modal-head"><h3>My listings</h3><button onclick="closeMyListings()">×</button></div>
      <div class="my-listings" id="myListingsContent"></div>
    </div>
  </div>
  <div class="modal" id="authModal">
    <div class="modal-card auth-card">
      <div class="modal-head"><h3 id="authTitle">Welcome to loop</h3><button onclick="pendingAction=null;closeAuth()">×</button></div>
      <div class="auth-tabs">
        <button id="loginTab" class="active" onclick="setAuthMode('login')">Log in</button>
        <button id="signupTab" onclick="setAuthMode('signup')">Sign up</button>
      </div>
      <form class="auth-form" onsubmit="submitAuth(event)">
        <label>Name<input id="authName" autocomplete="name" placeholder="Your name"></label>
        <label>Email<input id="authEmail" type="email" autocomplete="email" placeholder="you@example.com" required></label>
        <label>Password<input id="authPassword" type="password" autocomplete="current-password" minlength="4" required></label>
        <button class="btn btn-green" type="submit" id="authSubmit">Continue</button>
      </form>
    </div>
  </div>
  <div class="toast" id="toast"></div>

  <script>
    let currentCategory = "";

    async function loadListings(query="", category="") {
      const params = new URLSearchParams();
      if (query) params.set("q", query);
      if (category) params.set("category", category);
      const res = await fetch("/api/listings?" + params);
      const data = await res.json();
      renderListings(data.items);
      if (!data.items.length) document.getElementById("listingGrid").innerHTML =
        `<p>${query || category ? "No matching items." : "No items yet. List the first one!"}</p>`;
      document.getElementById("resultCount").textContent =
        `${data.items.length} item${data.items.length === 1 ? "" : "s"} ${query ? "for “" + query + "”" : "in your area"}`;
    }

    function renderListings(items) {
      const grid = document.getElementById("listingGrid");
      grid.innerHTML = items.map(item => `
        <article class="card" onclick="showItem('${item.id}')">
          <div class="card-img"><img src="${item.image}" alt="${item.title}"><button class="heart" onclick="event.stopPropagation();toast('Saved to favorites')">♡</button></div>
          <div class="card-body">
            <div class="card-meta"><div class="card-title">${item.title}</div><div class="rating">★ ${item.rating}</div></div>
            <div class="location">${item.location}</div>
            <div class="price">${item.currency_symbol || "$"}${item.price} <span>/ day</span></div>
          </div>
        </article>`).join("");
    }

    function runSearch(event) {
      event.preventDefault();
      loadListings(document.getElementById("searchInput").value, currentCategory);
      document.getElementById("listingGrid").scrollIntoView({behavior:"smooth"});
    }

    document.querySelectorAll(".chip").forEach(chip => chip.addEventListener("click", () => {
      document.querySelectorAll(".chip").forEach(c => c.classList.remove("active"));
      chip.classList.add("active");
      currentCategory = chip.dataset.category;
      loadListings(document.getElementById("searchInput").value, currentCategory);
    }));

    function openModal() { document.getElementById("listModal").classList.add("open"); }
    function closeModal() { document.getElementById("listModal").classList.remove("open"); }
    function openAuth() { document.getElementById("authModal").classList.add("open"); }
    function closeAuth() { document.getElementById("authModal").classList.remove("open"); }
    function closeCheckout() { document.getElementById("checkoutModal").classList.remove("open"); }
    function closeMyListings() { document.getElementById("myListingsModal").classList.remove("open"); }

    let authMode = "login";
    let pendingAction = null;
    function setAuthMode(mode) {
      authMode = mode;
      document.getElementById("loginTab").classList.toggle("active", mode === "login");
      document.getElementById("signupTab").classList.toggle("active", mode === "signup");
      document.getElementById("authTitle").textContent = mode === "login" ? "Welcome back" : "Create your account";
      document.getElementById("authSubmit").textContent = mode === "login" ? "Log in" : "Sign up";
    }

    function requireAuth(action) {
      if (localStorage.getItem("loopUser")) {
        if (action === "seller") openModal();
        if (action === "buyer") openCheckout();
        return;
      }
      pendingAction = action;
      openAuth();
    }

    function submitAuth(event) {
      event.preventDefault();
      const email = document.getElementById("authEmail").value.trim();
      const name = document.getElementById("authName").value.trim() || email.split("@")[0];
      localStorage.setItem("loopUser", JSON.stringify({name, email}));
      closeAuth();
      updateAuthNav();
      toast(authMode === "login" ? "Welcome back!" : "Account created!");
      if (pendingAction === "seller") openModal();
      if (pendingAction === "buyer") openCheckout();
      if (pendingAction === "listings") openMyListings();
      pendingAction = null;
    }

    function updateAuthNav() {
      const user = JSON.parse(localStorage.getItem("loopUser") || "null");
      document.getElementById("authNav").textContent = user ? "Hi, " + user.name : "Log in";
      document.getElementById("authNav").onclick = user ? () => toast("You are signed in") : openAuth;
    }

    async function shrinkPhoto(file) {
      try {
        const picture = await createImageBitmap(file);
        const scale = Math.min(1, 1600 / Math.max(picture.width, picture.height));
        const canvas = document.createElement("canvas");
        canvas.width = Math.round(picture.width * scale);
        canvas.height = Math.round(picture.height * scale);
        const context = canvas.getContext("2d");
        context.fillStyle = "white";
        context.fillRect(0, 0, canvas.width, canvas.height);
        context.drawImage(picture, 0, 0, canvas.width, canvas.height);
        const blob = await new Promise(done => canvas.toBlob(done, "image/jpeg", 0.85));
        return new File([blob], "photo.jpg", {type:"image/jpeg"});
      } catch (error) {
        return file;
      }
    }

    let aiKeywords = [];
    async function analyzePhoto() {
      aiKeywords = [];
      const file = document.getElementById("photo").files[0];
      if (!file) return;
      const form = new FormData();
      form.append("image", await shrinkPhoto(file));
      form.append("location", document.getElementById("itemLocation").value);
      document.getElementById("aiStatus").textContent = "AI is analyzing the image...";
      const res = await fetch("/api/analyze-image", {method:"POST", body:form});
      const data = await res.json();
      if (!res.ok) {
        document.getElementById("aiStatus").textContent = data.error || "AI analysis failed";
        return;
      }
      aiKeywords = data.keywords || [];
      document.getElementById("itemTitle").value = data.title;
      document.getElementById("itemCategory").value = data.category;
      document.getElementById("itemDescription").value = data.description;
      if (data.suggested_price) document.getElementById("itemPrice").value = data.suggested_price;
      document.getElementById("aiStatus").textContent = data.suggested_price
        ? "Details filled in. Check them before publishing."
        : "Details filled in. Add a location and upload again for a price suggestion.";
    }

    async function submitListing(event) {
      event.preventDefault();
      const fileInput = document.getElementById("photo");
      const form = new FormData();
      if (fileInput.files[0]) form.append("image", await shrinkPhoto(fileInput.files[0]));
      form.append("title", document.getElementById("itemTitle").value);
      form.append("category", document.getElementById("itemCategory").value);
      form.append("description", document.getElementById("itemDescription").value);
      form.append("location", document.getElementById("itemLocation").value);
      form.append("price", document.getElementById("itemPrice").value);
      const user = JSON.parse(localStorage.getItem("loopUser") || "null");
      if (user) {
        form.append("owner", user.name);
        form.append("owner_email", user.email);
      }
      form.append("keywords", aiKeywords.join(","));
      const res = await fetch("/api/listings", {method:"POST", body:form});
      if (!res.ok) return toast("Couldn't publish. Check the details and try again.");
      event.target.reset();
      aiKeywords = [];
      closeModal();
      toast("Your listing is live!");
      loadListings();
    }

    function toggleChat() {
      document.getElementById("chatPanel").classList.toggle("open");
      if (document.getElementById("chatPanel").classList.contains("open")) document.getElementById("chatInput").focus();
    }

    async function sendChat(event) {
      event.preventDefault();
      const input = document.getElementById("chatInput");
      const message = input.value.trim();
      if (!message) return;
      const messages = document.getElementById("chatMessages");
      messages.insertAdjacentHTML("beforeend", `<div class="bubble user">${escapeHtml(message)}</div>`);
      input.value = "";
      messages.scrollTop = messages.scrollHeight;
      const res = await fetch("/api/chat", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({message})});
      const data = await res.json();
      messages.insertAdjacentHTML("beforeend", `<div class="bubble bot">${data.reply}</div>`);
      messages.scrollTop = messages.scrollHeight;
      if (data.items) renderListings(data.items);
    }

    function escapeHtml(text) {
      const div = document.createElement("div"); div.textContent = text; return div.innerHTML;
    }

    let selectedItem = null;

    async function showItem(id) {
      const res = await fetch("/api/listings/" + id);
      if (!res.ok) return toast("This listing could not be opened");
      const item = await res.json();
      selectedItem = item;
      document.getElementById("detailContent").innerHTML = `
        <div class="modal-head"><h3>Rental details</h3><button onclick="closeDetail()">×</button></div>
        <div class="detail-layout">
          <img src="${item.image}" alt="${item.title}">
          <div class="detail-info">
            <div class="eyebrow">${item.category}</div>
            <h3>${item.title}</h3>
            <div class="detail-owner">Listed by <strong>${item.owner}</strong> · ★ ${item.rating} (${item.reviews} reviews)</div>
            <p class="detail-description">${item.description}</p>
            <div class="detail-meta"><strong>${item.location}</strong><strong>${item.currency_symbol}${item.price} <span style="color:#6f766c;font-size:12px">/ day</span></strong></div>
            <div class="detail-actions">
              <label style="font-size:13px;font-weight:700">Rental start date
                <input type="date" id="rentalDate" min="${new Date().toISOString().split("T")[0]}">
              </label>
              <label style="font-size:13px;font-weight:700">Rental end date
                <input type="date" id="rentalEndDate" min="${new Date().toISOString().split("T")[0]}">
              </label>
              <button class="btn btn-green" onclick="requireAuth('buyer')">Request to rent</button>
            </div>
          </div>
        </div>`;
      document.getElementById("detailModal").classList.add("open");
      fetch("/api/recommend", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({item_id:id})});
    }

    function closeDetail() { document.getElementById("detailModal").classList.remove("open"); }

    function openCheckout() {
      if (!selectedItem) return;
      closeDetail();
      const detailDate = document.getElementById("rentalDate");
      document.getElementById("checkoutDate").value = detailDate ? detailDate.value : "";
      document.getElementById("checkoutDate").min = new Date().toISOString().split("T")[0];
      const detailEnd = document.getElementById("rentalEndDate");
      document.getElementById("checkoutEndDate").value = detailEnd ? detailEnd.value : "";
      updateTotal();
      document.getElementById("deliveryAddress").value = "";
      document.getElementById("cardFields").style.display = "none";
      document.querySelector('input[name="payment"][value="delivery"]').checked = true;
      document.querySelectorAll(".payment-option").forEach(el => el.classList.remove("selected"));
      document.querySelectorAll(".payment-option")[0].classList.add("selected");
      document.getElementById("checkoutModal").classList.add("open");
    }

    function updateTotal() {
      const start = document.getElementById("checkoutDate").value;
      const endInput = document.getElementById("checkoutEndDate");
      endInput.min = start || new Date().toISOString().split("T")[0];
      const end = endInput.value;
      const total = document.getElementById("rentalTotal");
      if (!start || !end || end < start) { total.textContent = ""; return; }
      const days = Math.max(1, Math.round((new Date(end) - new Date(start)) / 86400000));
      total.textContent = `${days} day${days === 1 ? "" : "s"} · Total ${selectedItem.currency_symbol}${days * selectedItem.price}`;
    }

    function toggleCardFields() {
      const selected = document.querySelector('input[name="payment"]:checked').value;
      document.getElementById("cardFields").style.display = selected === "card" ? "grid" : "none";
      document.querySelectorAll(".payment-option").forEach((el, index) => {
        el.classList.toggle("selected", (index === 0 && selected === "delivery") || (index === 1 && selected === "card"));
      });
    }

    async function submitBooking(event) {
      event.preventDefault();
      const payment = document.querySelector('input[name="payment"]:checked').value;
      const address = document.getElementById("deliveryAddress").value.trim();
      const rentalDate = document.getElementById("checkoutDate").value;
      const endDate = document.getElementById("checkoutEndDate").value;
      if (!address || !rentalDate || !endDate) return toast("Add a delivery address and both dates");
      if (endDate < rentalDate) return toast("End date can't be before the start date");
      if (payment === "card") {
        const cardNumber = document.getElementById("cardNumber").value.trim();
        if (!cardNumber) return toast("Enter card details for upfront payment");
      }
      const user = JSON.parse(localStorage.getItem("loopUser") || "null");
      const res = await fetch("/api/bookings", {
        method:"POST",
        headers:{"Content-Type":"application/json"},
        body:JSON.stringify({
          listing_id:selectedItem.id,
          buyer_name:user.name,
          buyer_email:user.email,
          delivery_address:address,
          rental_date:rentalDate,
          end_date:endDate,
          payment_method:payment
        })
      });
      const result = await res.json();
      if (!res.ok) return toast(result.error || "Booking failed");
      event.target.reset();
      closeCheckout();
      toast(payment === "card" ? "Booking saved (demo: card not charged)" : "Booking confirmed — pay after delivery");
    }

    async function openMyListings() {
      const user = JSON.parse(localStorage.getItem("loopUser") || "null");
      if (!user) { pendingAction = "listings"; return openAuth(); }
      const res = await fetch("/api/my-listings?email=" + encodeURIComponent(user.email));
      if (!res.ok) return toast("Couldn't load your listings. Restart the server and try again.");
      const data = await res.json();
      const content = document.getElementById("myListingsContent");
      if (!data.items.length) {
        content.innerHTML = `<p style="color:#6f766c">You haven't posted any rentals yet.</p><button class="btn btn-green" onclick="closeMyListings();openModal()">List your first item</button>`;
      } else {
        content.innerHTML = data.items.map(item => `
          <div class="listing-row">
            <img src="${item.image}" alt="${item.title}">
            <div><strong>${item.title}</strong><span>${item.location} · ${item.currency_symbol}${item.price}/day</span></div>
            <button class="chip" onclick="closeMyListings();showItem('${item.id}')">View</button>
            <button class="chip" onclick="deleteListing('${item.id}')">Delete</button>
          </div>`).join("");
      }
      document.getElementById("myListingsModal").classList.add("open");
    }

    async function deleteListing(id) {
      const user = JSON.parse(localStorage.getItem("loopUser") || "null");
      if (!user || !confirm("Delete this listing? This can't be undone.")) return;
      const res = await fetch(`/api/listings/${id}?email=${encodeURIComponent(user.email)}`, {method:"DELETE"});
      if (!res.ok) return toast("Couldn't delete that listing");
      toast("Listing deleted");
      loadListings();
      openMyListings();
    }

    function toast(text) {
      const el = document.getElementById("toast");
      el.textContent = text; el.classList.add("show");
      setTimeout(() => el.classList.remove("show"), 2200);
    }

    updateAuthNav();
    loadListings();
  </script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(PAGE)


@app.route("/api/listings", methods=["GET", "POST"])
def api_listings():
    if request.method == "POST":
        image = request.files.get("image")
        image_url = "https://images.unsplash.com/photo-1500530855697-b586d89ba3ee?auto=format&fit=crop&w=900&q=85"
        if image and image.filename:
            filename = f"{uuid.uuid4().hex}_{secure_filename(image.filename)}"
            save_image(image, filename)
            image_url = f"/uploads/{filename}"

        item = {
            "id": str(uuid.uuid4()),
            "title": request.form.get("title", "New Rental"),
            "category": request.form.get("category", "Electronics"),
            "location": request.form.get("location", "Nearby"),
            "price": int(request.form.get("price", 40)),
            "rating": 5.0, "reviews": 0,
            "owner": request.form.get("owner", "You"),
            "owner_email": request.form.get("owner_email", ""),
            "image": image_url,
            "description": request.form.get("description", ""),
            "keywords": [k for k in request.form.get("keywords", "").split(",") if k],
            "available": True, "featured": False,
        }
        listings.insert(0, item)
        save_record("listings", item)
        return jsonify({"ok": True, "item": add_currency(item)})

    category = request.args.get("category", "")
    query = request.args.get("q", "").strip()
    results = semantic_search(query) if query else listings
    if category:
        results = [item for item in results if item["category"].lower() == category.lower()]
    return jsonify({"items": [add_currency(item) for item in results]})


@app.route("/api/my-listings")
def my_listings():
    email = request.args.get("email", "").strip().lower()
    items = [
        add_currency(item) for item in listings
        if email and item.get("owner_email", "").lower() == email
    ]
    return jsonify({"items": items})


@app.route("/api/bookings", methods=["POST"])
def create_booking():
    data = request.get_json(silent=True) or {}
    item = next((i for i in listings if i["id"] == data.get("listing_id")), None)
    if not item:
        return jsonify({"error": "Listing not found"}), 404

    address = str(data.get("delivery_address", "")).strip()
    if not address:
        return jsonify({"error": "Enter a delivery address"}), 400

    try:
        rental_date = datetime.strptime(str(data.get("rental_date", "")), "%Y-%m-%d").date()
    except ValueError:
        return jsonify({"error": "Choose a rental start date"}), 400
    # One day of slack covers time zone differences with the browser.
    if rental_date < (datetime.now() - timedelta(days=1)).date():
        return jsonify({"error": "The rental date is in the past"}), 400

    try:
        end_date = datetime.strptime(str(data.get("end_date", "")), "%Y-%m-%d").date()
    except ValueError:
        return jsonify({"error": "Choose a rental end date"}), 400
    if end_date < rental_date:
        return jsonify({"error": "End date can't be before the start date"}), 400
    days = max(1, (end_date - rental_date).days)

    payment = data.get("payment_method")
    if payment not in ("delivery", "card"):
        return jsonify({"error": "Choose a payment option"}), 400

    booking = {
        "id": str(uuid.uuid4()),
        "listing_id": item["id"],
        "buyer_name": data.get("buyer_name", ""),
        "buyer_email": data.get("buyer_email", ""),
        "delivery_address": address,
        "rental_date": rental_date.isoformat(),
        "end_date": end_date.isoformat(),
        "days": days,
        "total": days * item["price"],
        "payment_method": payment,
        # No payment gateway is connected, so nothing has been collected.
        "payment_status": "unpaid",
    }
    bookings.append(booking)
    save_record("bookings", booking)
    return jsonify({"ok": True, "booking": booking}), 201


@app.route("/api/listings/<listing_id>", methods=["DELETE"])
def delete_listing(listing_id):
    email = request.args.get("email", "").strip().lower()
    item = next((i for i in listings if i["id"] == listing_id), None)
    if not item:
        return jsonify({"error": "Listing not found"}), 404
    if not email or item.get("owner_email", "").lower() != email:
        return jsonify({"error": "You can only delete your own listings"}), 403

    listings.remove(item)
    photo = item["image"].removeprefix("/uploads/") if item["image"].startswith("/uploads/") else None
    if DATABASE_URL:
        with db() as conn:
            conn.execute("DELETE FROM listings WHERE id = %s", (listing_id,))
            if photo:
                conn.execute("DELETE FROM images WHERE name = %s", (photo,))
    else:
        with open(DATA_FILE, "w", encoding="utf-8") as f:
            json.dump({"listings": listings, "bookings": bookings}, f, indent=2)
        if photo:
            path = os.path.join(app.config["UPLOAD_FOLDER"], os.path.basename(photo))
            if os.path.exists(path):
                os.remove(path)
    return jsonify({"ok": True})


@app.route("/api/listings/<listing_id>", methods=["GET"])
def api_listing_detail(listing_id):
    item = next((item for item in listings if item["id"] == listing_id), None)
    if not item:
        return jsonify({"error": "Listing not found"}), 404
    return jsonify(add_currency(item))


@app.route("/api/analyze-image", methods=["POST"])
def analyze_image():
    image = request.files.get("image")
    if not image:
        return jsonify({"error": "Choose a photo first"}), 400
    if not gemini_key():
        return jsonify({"error": "AI is off: set GEMINI_API_KEY and restart the server"}), 503
    try:
        result = analyze_photo(image.stream, request.form.get("location", "").strip())
    except RuntimeError as error:
        return jsonify({"error": str(error)}), 502
    except Exception as error:
        app.logger.exception("Photo analysis failed")
        return jsonify({"error": f"AI analysis failed: {type(error).__name__}"}), 502
    return jsonify(result)


@app.route("/api/recommend", methods=["POST"])
def recommend():
    item_id = (request.get_json(silent=True) or {}).get("item_id")
    selected = next((item for item in listings if item["id"] == item_id), None)
    if selected:
        user_history.append(selected["category"])

    counts = {}
    for category in user_history:
        counts[category] = counts.get(category, 0) + 1
    preferred = max(counts, key=counts.get) if counts else "Cameras"
    items = [item for item in listings if item["category"] == preferred]
    if len(items) < 4:
        items += [item for item in listings if item not in items][:4 - len(items)]
    return jsonify({"items": [add_currency(item) for item in items[:4]], "preferred_category": preferred})


@app.route("/api/chat", methods=["POST"])
def chat():
    message = (request.get_json(silent=True) or {}).get("message", "")
    lower = message.lower()
    results = semantic_search(message)
    if any(word in lower for word in ["cheap", "budget"]):
        results = sorted(results, key=lambda item: item["price"])
    results = results[:3]

    if not results:
        reply = "I couldn’t find a matching listing yet. Try a different word."
    else:
        names = ", ".join(
            f"{escape(item['title'])} ({location_currency(item['location'])[1]}{item['price']}/day)"
            for item in results
        )
        reply = f"Here’s what I found: {names}."

    return jsonify({"reply": reply, "items": [add_currency(item) for item in results]})


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    if DATABASE_URL:
        with db() as conn:
            row = conn.execute("SELECT data FROM images WHERE name = %s", (filename,)).fetchone()
        if not row:
            return "Not found", 404
        response = send_file(io.BytesIO(row[0]), download_name=filename)
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=int(os.environ.get("PORT", "5001")))



