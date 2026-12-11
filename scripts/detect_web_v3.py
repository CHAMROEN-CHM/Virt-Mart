"""
Virtual Mart v3 - Counter Detection + Flask Server  (single camera)

Flow:
  scanning  -> products are detected and listed on the counter screen
  pending   -> DONE pressed: the list is frozen; the page shows Pay / Back to scanning
  paid      -> PAY pressed: the sale is saved and the receipt (JPG + PDF) is generated.
               The page shows the receipt with Download PDF / Print links.
  clearing  -> waiting for the paid items to leave the counter

Run:  python3 detect_web_v3.py
Open: http://localhost:5000
"""

import json
import re
import sqlite3
import threading
import time
import uuid
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_from_directory
from ultralytics import YOLO

from transaction.receipt import RECEIPT_DIR, generate_receipt

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR           = Path(__file__).resolve().parent.parent
PRODUCT_MODEL_PATH = BASE_DIR / "runs/detect/train-v1/weights/best.pt"
DB_PATH            = BASE_DIR / "backend/db/customers.db"

# ── Settings ──────────────────────────────────────────────────────────────────
# 127.0.0.1 = only this computer can reach the server. Do not expose it to the
# network without adding authentication: anyone could call /api/paid.
FLASK_HOST       = "127.0.0.1"
FLASK_PORT       = 5000
CAMERA_SOURCE    = 2        # 0 = first webcam. Try 1 or 2 if it does not open
FRAME_WIDTH      = 640
FRAME_HEIGHT     = 480
DETECT_EVERY_N   = 3
IMAGE_SIZE       = 480        # smaller = faster. Use 640 if products are missed
PAID_SCREEN_SECONDS = 2      # minimum time on "Payment Confirmed" before clearing
RECEIPT_NAME     = re.compile(r"Receipt_CUST_\d+\.(jpg|pdf)")

# ── Anti-random-detection filters ─────────────────────────────────────────────
# A detection only counts if ALL of these pass:
CONF_THRESHOLD   = 0.65       # default minimum confidence for every product
CLASS_MIN_CONF   = {          # per product override (raise a product that gives false hits)
    # "Coca-Cola": 0.80,
}
MIN_BOX_AREA     = 0.02       # box must cover >= 2% of the frame (ignores tiny/far things)
MIN_BOX_SIDE     = 0.10       # and each side >= 10% of the frame
FRAMES_TO_ADD    = 6          # must be seen in this many detection runs in a row
FRAMES_TO_REMOVE = 6          # must be missing for this many runs before it is removed
SHOW_REJECTED    = True       # draw ignored detections in grey, to help you tune

# Model class name -> (display name, price)
PRODUCTS = {
    "CH-Peach-Tea":  ("CH Peach Tea", 0.75),
    "Coca-Cola":     ("Coca Cola",    0.50),
    "V-Cola":        ("V Cola",       0.75),
    "V-Water":       ("V Water",      0.25),
    "V-lemon-Tea":   ("V Lemon Tea",  0.75),
}
PRICES = {display: price for display, price in PRODUCTS.values()}


# ── Product tracking ──────────────────────────────────────────────────────────
class ProductTracker:
    """Changes a quantity only after the new reading has been stable."""

    def __init__(self):
        self.confirmed = {}                 # {display_name: qty}
        self._up = defaultdict(list)        # recent readings above confirmed
        self._down = defaultdict(list)      # recent readings below confirmed

    def update(self, detected: dict) -> dict:
        for name in set(detected) | set(self.confirmed) | set(self._up):
            seen = detected.get(name, 0)
            have = self.confirmed.get(name, 0)

            if seen > have:
                self._down.pop(name, None)
                self._up[name].append(seen)
                if len(self._up[name]) >= FRAMES_TO_ADD:
                    # min(): only count what was visible in every reading
                    self.confirmed[name] = min(self._up.pop(name))
            elif seen < have:
                self._up.pop(name, None)
                self._down[name].append(seen)
                if len(self._down[name]) >= FRAMES_TO_REMOVE:
                    qty = max(self._down.pop(name))
                    if qty:
                        self.confirmed[name] = qty
                    else:
                        del self.confirmed[name]
            else:
                self._up.pop(name, None)
                self._down.pop(name, None)
        return dict(self.confirmed)


# ── Database ──────────────────────────────────────────────────────────────────
def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB_PATH)) as con, con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT,
                items_json  TEXT,
                total       REAL,
                timestamp   TEXT,
                status      TEXT
            )
        """)


def save_transaction(sid, items, total, status):
    # Local time is passed explicitly: SQLite's datetime('now') is UTC
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with closing(sqlite3.connect(DB_PATH)) as con, con:
        con.execute(
            "INSERT INTO transactions (session_id, items_json, total, timestamp, status) "
            "VALUES (?,?,?,?,?)",
            (sid, json.dumps(items), total, now, status),
        )


def get_today_sales():
    today = datetime.now().strftime("%Y-%m-%d")
    with closing(sqlite3.connect(DB_PATH)) as con:
        return con.execute(
            "SELECT items_json, total FROM transactions "
            "WHERE date(timestamp) = ? AND status = 'paid'",
            (today,),
        ).fetchall()


# ── Cart / order state ────────────────────────────────────────────────────────
def cart_total(items: dict) -> float:
    return round(sum(i["qty"] * i["price"] for i in items.values()), 2)


def new_session_id() -> str:
    return uuid.uuid4().hex[:12]


class Store:
    """All shared state, protected by a single lock."""

    def __init__(self):
        self.lock = threading.RLock()
        self.camera = {}           # confirmed {display_name: qty}
        self.state = "scanning"
        self.session_id = new_session_id()
        self.order = {}            # frozen item list while pending / paid
        self.paid_at = 0.0
        self.last_paid = None      # makes a repeated /api/paid harmless
        self.show_receipt = False  # receipt stays on screen during paid / clearing
        self.receipt_lock = threading.Lock()   # one receipt per sale, even on double clicks

    def live_items(self) -> dict:
        return {
            name: {"qty": qty, "price": PRICES[name]}
            for name, qty in sorted(self.camera.items()) if qty > 0
        }

    def set_camera(self, confirmed: dict):
        with self.lock:
            self.camera = dict(confirmed)

    def _tick(self):
        """Time-based and counter-based state changes."""
        # Stay on "paid" until the receipt exists, so a failed receipt can be retried
        if (self.state == "paid" and self.last_paid["receipt"]
                and time.monotonic() - self.paid_at >= PAID_SCREEN_SECONDS):
            self.state, self.order = "clearing", {}
            self.session_id = new_session_id()   # next customer, new order
        if self.state == "clearing" and not self.live_items():
            self.state, self.show_receipt = "scanning", False

    def _receipt_info(self):
        if not (self.show_receipt and self.last_paid):
            return None
        p = self.last_paid
        return {"session_id": p["session_id"], "jpg": p["receipt"],
                "pdf": p["receipt_pdf"], "error": p["receipt_error"]}

    def snapshot(self) -> dict:
        with self.lock:
            self._tick()
            if self.state in ("pending", "paid"):
                items = self.order
            elif self.state == "scanning":
                items = self.live_items()
            else:
                items = {}
            return {
                "items":      {n: i["qty"] for n, i in items.items()},
                "prices":     {n: i["price"] for n, i in items.items()},
                "total":      cart_total(items),
                "session_id": self.session_id,
                "status":     self.state,
                "receipt":    self._receipt_info(),
            }

    def done(self, sid):
        """DONE button: freeze the current list."""
        with self.lock:
            self._tick()
            if sid != self.session_id:
                return "The cart changed. Please try again."
            if self.state == "pending":
                return None
            items = self.live_items()
            if self.state != "scanning" or not items:
                return "There are no products to check out."
            self.order, self.state = items, "pending"
            return None

    def pay(self, sid):
        """PAY button. Saves the sale once, then makes sure its receipt exists.

        Returns the paid order (a copy), or None if this order is no longer open.
        Calling it again for the same session never saves or charges twice: it
        only retries the receipt if the previous attempt failed.
        """
        with self.lock:
            if not (self.last_paid and self.last_paid["session_id"] == sid):
                if self.state != "pending" or sid != self.session_id:
                    return None
                total = cart_total(self.order)
                # Save first: if this fails, the order stays pending and can be retried
                save_transaction(sid, self.order, total, "paid")
                self.last_paid = {"session_id": sid, "items": dict(self.order),
                                  "total": total, "receipt": None,
                                  "receipt_pdf": None, "receipt_error": None}
                self.state, self.paid_at = "paid", time.monotonic()
                self.show_receipt = True
            paid = self.last_paid

        # Outside the main lock: drawing the receipt must not freeze the screen
        with self.receipt_lock:
            if paid["receipt"] is None:
                try:
                    jpg, pdf = generate_receipt(paid["items"], paid["total"])
                    result = {"receipt": Path(jpg).name, "receipt_pdf": Path(pdf).name,
                              "receipt_error": None}
                except Exception as e:
                    print(f"[Receipt] Failed for session {sid}: {e}")
                    result = {"receipt_error": f"Receipt could not be created: {e}"}
                with self.lock:
                    paid.update(result)
        with self.lock:
            return dict(paid)

    def cancel(self, sid) -> bool:
        """Back to scanning. Products stay in the cart."""
        with self.lock:
            if self.state != "pending" or sid != self.session_id:
                return False
            save_transaction(sid, self.order, cart_total(self.order), "cancelled")
            self.state, self.order = "scanning", {}
            self.session_id = new_session_id()   # old pages' buttons stop working
            return True

    def clear(self):
        """Discard the cart. A new one starts once the counter is empty."""
        with self.lock:
            self.state, self.order, self.show_receipt = "clearing", {}, False
            self.session_id = new_session_id()


store = Store()


# ── Camera detection thread ───────────────────────────────────────────────────
latest_jpeg = None


def encode_jpeg(frame) -> bytes:
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def offline_frame() -> bytes:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(frame, "Camera offline", (170, 245),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (160, 160, 160), 2)
    return encode_jpeg(frame)


def open_camera(source):
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    return cap


def classify(model, result, frame_w: int, frame_h: int):
    """Split raw detections into accepted ones (counted) and rejected ones (ignored)."""
    detected, accepted, rejected = defaultdict(int), [], []
    frame_area = frame_w * frame_h
    for box in result.boxes:
        cls_name = model.names[int(box.cls[0])]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        w, h = x2 - x1, y2 - y1

        product = PRODUCTS.get(cls_name)
        if product is None:                       # never sell an item with no price
            continue
        name, price = product

        too_small = (w * h < MIN_BOX_AREA * frame_area
                     or w < MIN_BOX_SIDE * frame_w or h < MIN_BOX_SIDE * frame_h)
        too_weak = conf < CLASS_MIN_CONF.get(cls_name, CONF_THRESHOLD)
        label = f"{name} {conf:.2f}"

        if too_small or too_weak:
            rejected.append(((x1, y1, x2, y2), label))
        else:
            detected[name] += 1
            accepted.append(((x1, y1, x2, y2), f"{label} ${price:.2f}"))
    return detected, accepted, rejected


def detect_loop(model, shared: dict, new_frame: threading.Condition):
    """Runs the model on the newest frame only. Old frames are skipped."""
    tracker, generation, last_count = ProductTracker(), 0, 0
    # Ask the model for weak hits too (0.25) so they can be shown as "rejected".
    # classify() decides what actually counts.
    floor = 0.25 if SHOW_REJECTED else min([CONF_THRESHOLD, *CLASS_MIN_CONF.values()])
    while True:
        with new_frame:
            new_frame.wait_for(lambda: shared["count"] - last_count >= DETECT_EVERY_N)
            frame, last_count = shared["frame"], shared["count"]
            if shared["generation"] != generation:      # camera was reconnected
                tracker, generation = ProductTracker(), shared["generation"]
        try:
            # agnostic_nms: one object can only get ONE label (not Dasani AND Peach Tea)
            result = model(frame, conf=floor, iou=0.5, imgsz=IMAGE_SIZE,
                           agnostic_nms=True, verbose=False)[0]
            h, w = frame.shape[:2]
            detected, accepted, rejected = classify(model, result, w, h)
            confirmed = tracker.update(detected)
            with new_frame:                  # ignore results from before an unplug
                if shared["generation"] == generation:
                    shared["boxes"] = accepted
                    shared["rejected"] = rejected if SHOW_REJECTED else []
                    store.set_camera(confirmed)
        except Exception as e:
            print(f"[CAM] Detection error: {e}")
            time.sleep(0.5)


def camera_thread(source: int, model):
    """Reads and streams video. Never waits for the model."""
    global latest_jpeg
    cap = open_camera(source)
    shared = {"frame": None, "count": 0, "generation": 0, "boxes": [], "rejected": []}
    new_frame = threading.Condition()
    threading.Thread(target=detect_loop, args=(model, shared, new_frame),
                     daemon=True).start()
    failures = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            failures += 1
            if failures >= 30:  # unplugged: drop its products and reconnect
                print(f"[CAM] Camera {source} unavailable, retrying...")
                with new_frame:
                    shared["generation"] += 1
                    shared["boxes"], shared["rejected"] = [], []
                    store.set_camera({})
                failures = 0
                latest_jpeg = offline_frame()
                cap.release()
                time.sleep(2)
                cap = open_camera(source)
            time.sleep(0.05)
            continue
        failures = 0

        with new_frame:
            shared["frame"] = frame.copy()       # clean copy, without boxes
            shared["count"] += 1
            boxes, rejected = shared["boxes"], shared["rejected"]
            new_frame.notify()

        for (x1, y1, x2, y2), label in rejected:        # grey = seen but NOT counted
            cv2.rectangle(frame, (x1, y1), (x2, y2), (130, 130, 130), 1)
            cv2.putText(frame, label, (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (130, 130, 130), 1)
        for (x1, y1, x2, y2), label in boxes:           # green = counted
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(frame, label, (x1, max(y1 - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)
        latest_jpeg = encode_jpeg(frame)


# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)


def mjpeg():
    placeholder = offline_frame()
    while True:
        frame = latest_jpeg or placeholder
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        time.sleep(0.05)


@app.route("/video")
def video():
    return Response(mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


def requested_session() -> str:
    # Requiring a JSON body also blocks plain cross-site form posts
    return (request.get_json(silent=True) or {}).get("session_id", "")


@app.route("/api/cart")
def api_cart():
    return jsonify(store.snapshot())


@app.route("/api/done", methods=["POST"])
def api_done():
    error = store.done(requested_session())
    if error:
        return jsonify(ok=False, error=error), 409
    return jsonify(ok=True)


@app.route("/api/paid", methods=["POST"])
def api_paid():
    order = store.pay(requested_session())
    if order is None:
        return jsonify(ok=False, error="This order is no longer open."), 409
    if order["receipt_error"] and not order["receipt"]:
        # The payment IS saved. Only the receipt failed: the page offers a retry.
        return jsonify(ok=False, paid=True, error=order["receipt_error"], **order), 500
    return jsonify(ok=True, paid=True, **order)


@app.route("/receipt/<name>")
def receipt_file(name):
    # Only our own receipt files. <name> cannot contain "/", and the pattern
    # rejects anything else (no "..", no other files in the folder).
    if not RECEIPT_NAME.fullmatch(name):
        abort(404)
    return send_from_directory(RECEIPT_DIR, name, max_age=0)


@app.route("/api/cancel", methods=["POST"])
def api_cancel():
    ok = store.cancel(requested_session())
    return jsonify(ok=ok), 200 if ok else 409


@app.route("/api/clear", methods=["POST"])
def api_clear():
    if not request.is_json:
        return jsonify(ok=False), 415
    store.clear()
    return jsonify(ok=True, session_id=store.session_id)


@app.route("/api/sales/today")
def api_sales_today():
    rows = get_today_sales()
    qty, revenue = defaultdict(int), defaultdict(float)
    for items_json, _ in rows:
        for name, info in json.loads(items_json).items():
            qty[name] += info["qty"]
            revenue[name] += info["qty"] * info["price"]
    top = sorted(qty, key=lambda n: qty[n], reverse=True)
    return jsonify(
        transactions=len(rows),
        total_revenue=round(sum(r[1] for r in rows), 2),
        top_products=[{"name": n, "qty": qty[n], "revenue": round(revenue[n], 2)}
                      for n in top],
    )


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Virtual Mart</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background:#0d0d1a; color:#eee; font-family:'Segoe UI',sans-serif; padding:20px; }
  main { max-width:900px; margin:0 auto; }
  h1 { text-align:center; color:#f5a623; font-size:2.2rem; margin-bottom:16px; }
  .camera { display:block; width:100%; max-width:720px; margin:0 auto 16px;
            border:2px solid #2e2e4e; border-radius:10px; }
  .panel { background:#12122a; border:1px solid #2e2e4e; border-radius:12px; padding:20px; }
  table { width:100%; border-collapse:collapse; font-size:1.3rem; }
  th { color:#999; font-size:.9rem; text-align:right; padding:6px 8px; }
  td { text-align:right; padding:10px 8px; border-top:1px solid #23234a; }
  th:first-child, td:first-child { text-align:left; }
  .total { display:flex; justify-content:space-between; color:#f5a623; font-size:2rem;
           font-weight:700; border-top:2px solid #44446e; padding:12px 8px 0; }
  .empty { color:#888; font-size:1.4rem; text-align:center; padding:30px 0; }
  button { width:100%; margin-top:16px; padding:18px; font-size:1.6rem; font-weight:700;
           border:0; border-radius:10px; cursor:pointer; }
  #done, #pay { background:#00c851; color:#04210f; }
  #retry { background:#f5a623; color:#2a1a00; }
  button:disabled { background:#2a2a45 !important; color:#777 !important; cursor:not-allowed; }
  #back { background:transparent; color:#ccc; border:1px solid #55557a; font-size:1.1rem; padding:12px; }
  #message { text-align:center; margin-top:12px; font-size:1.2rem; color:#f5a623; min-height:1.5em; }
  #receipt { text-align:center; margin-bottom:16px; }
  #receipt h2 { color:#00c851; font-size:2rem; margin-bottom:12px; }
  #receipt-img { max-width:100%; max-height:70vh; border-radius:8px; border:1px solid #2e2e4e; }
  #receipt-error { color:#ff5c5c; font-size:1.2rem; margin-top:8px; }
  .links { display:flex; gap:12px; justify-content:center; margin-top:12px; }
  .links a { flex:1; max-width:260px; padding:14px; border-radius:10px; font-size:1.2rem;
             font-weight:700; text-decoration:none; background:#2e2e5e; color:#fff; }
  [hidden] { display:none !important; }
</style>
</head>
<body>
<main>
  <h1>🛒 Virtual Mart</h1>
  <img class="camera" src="/video" alt="Camera">
  <section class="panel">
    <div id="receipt" hidden>
      <h2>✅ Payment Confirmed</h2>
      <img id="receipt-img" alt="Receipt" hidden>
      <p id="receipt-error" role="alert" hidden></p>
      <button id="retry" hidden>↻ Retry receipt</button>
      <div class="links" id="links" hidden>
        <a id="pdf" download>⬇ Download PDF</a>
        <a id="print" href="#">🖨 Print</a>
      </div>
    </div>
    <p class="empty" id="empty">Place products on counter...</p>
    <div id="list" hidden>
      <table>
        <thead><tr><th>Product</th><th>Qty</th><th>Price</th><th>Subtotal</th></tr></thead>
        <tbody id="rows"></tbody>
      </table>
      <div class="total"><span>Total:</span><span id="total"></span></div>
    </div>
    <button id="done" disabled>✔ Done</button>
    <button id="pay" hidden>💵 Pay</button>
    <button id="back" hidden>← Back to scanning</button>
    <p id="message" role="status"></p>
  </section>
</main>
<script>
const $ = id => document.getElementById(id);
const money = v => '$' + v.toFixed(2);
const receiptUrl = name => '/receipt/' + encodeURIComponent(name);
let cart = null, error = '', errorUntil = 0, busy = false, busyText = '';

async function post(url, sessionId = cart && cart.session_id, text = '') {
  if (!cart || busy) return;
  busy = true; busyText = text;
  render();
  try {
    const res = await fetch(url, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({session_id: sessionId})
    });
    if (!res.ok) {
      error = (await res.json()).error || 'Please try again.';
      errorUntil = Date.now() + 4000;
    }
  } catch (e) {
    error = 'Cannot reach the server.'; errorUntil = Date.now() + 4000;
  }
  busy = false; busyText = '';
  await refresh();
}

function renderReceipt(r) {
  $('receipt').hidden = !r;
  if (!r) return;
  const img = $('receipt-img');
  if (r.jpg && img.dataset.name !== r.jpg) {     // only reload when it changes
    img.dataset.name = r.jpg;
    img.src = receiptUrl(r.jpg);
  }
  img.hidden = !r.jpg;
  $('links').hidden = !r.jpg;
  if (r.pdf) $('pdf').href = receiptUrl(r.pdf);
  const failed = !r.jpg && !!r.error;
  $('receipt-error').hidden = !failed;
  $('receipt-error').textContent = failed
    ? '⚠ ' + r.error + ' The payment is saved. Press Retry receipt.' : '';
  $('retry').hidden = !failed;
  $('retry').disabled = busy;
}

function printReceipt() {
  const r = cart && cart.receipt;
  if (!r || !r.jpg) return;
  const frame = document.createElement('iframe');
  frame.style.display = 'none';
  frame.srcdoc = '<img src="' + receiptUrl(r.jpg) + '" style="max-width:100%" onload="print()">';
  document.body.append(frame);
  setTimeout(() => frame.remove(), 60000);
}

function render() {
  const names = Object.keys(cart.items);
  const pending = cart.status === 'pending';
  const paid = cart.status === 'paid';
  renderReceipt(cart.receipt);
  $('list').hidden = !names.length || paid;
  $('empty').hidden = !!names.length || paid;
  $('empty').textContent = cart.status === 'clearing'
    ? 'Please remove all items from the counter' : 'Place products on counter...';
  $('rows').replaceChildren(...names.map(name => {
    const qty = cart.items[name], price = cart.prices[name];
    const tr = document.createElement('tr');
    for (const text of [name, qty, money(price), money(qty * price)])
      tr.insertCell().textContent = text;
    return tr;
  }));
  $('total').textContent = money(cart.total);
  $('done').hidden = cart.status !== 'scanning';
  $('done').disabled = busy || !names.length;
  $('pay').hidden = !pending;
  $('pay').disabled = busy;
  $('back').hidden = !pending;
  $('back').disabled = busy;
  $('message').textContent = Date.now() < errorUntil ? error : busyText ? busyText :
    pending ? 'Order frozen. Press Pay once the customer has paid.' : '';
}

async function refresh() {
  try {
    cart = await (await fetch('/api/cart', {cache: 'no-store'})).json();
    render();
  } catch (e) {
    $('done').disabled = true;
    $('message').textContent = 'Cannot reach the server.';
  }
}

$('done').onclick = () => post('/api/done');
$('pay').onclick = () => post('/api/paid', cart.session_id, '⏳ Saving payment and creating the receipt...');
$('retry').onclick = () => cart.receipt &&
  post('/api/paid', cart.receipt.session_id, '⏳ Creating the receipt...');
$('back').onclick = () => post('/api/cancel');
$('print').onclick = e => { e.preventDefault(); printReceipt(); };
(async function loop() { await refresh(); setTimeout(loop, 500); })();
</script>
</body>
</html>"""


@app.route("/")
def index():
    return PAGE


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    if not PRODUCT_MODEL_PATH.exists():
        raise SystemExit(f"[Model] Not found: {PRODUCT_MODEL_PATH}")
    init_db()

    print("[Model] Loading product detection model...")
    model = YOLO(str(PRODUCT_MODEL_PATH))
    unknown = set(model.names.values()) - set(PRODUCTS)
    if unknown:
        print(f"[Model] WARNING: no price for these classes, ignored: {unknown}")
    threading.Thread(target=camera_thread, args=(CAMERA_SOURCE, model),
                     daemon=True).start()

    print(f"[Server] Open http://localhost:{FLASK_PORT} on the counter screen")
    app.run(host=FLASK_HOST, port=FLASK_PORT, threaded=True)


if __name__ == "__main__":
    main()