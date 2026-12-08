# 🛒 Virtual Mart

A checkout system for a small shop. Put drinks on the counter and the webcam
works out what they are and adds them up. The cashier presses **Done**, the order
shows up in my Telegram, I tap **Confirm Payment**, and the receipt arrives as a PDF.

It recognises six products: CH Peach Tea, Coca-Cola, Dasani, V-Cola, V-Water and
V Lemon Tea. The model is YOLO11s, trained on my own photos.

> Work in progress. The model can still confuse similar bottles, so I'm collecting
> more photos to balance the dataset.

## How it works

1. The webcam watches the counter and YOLO11 detects the products.
2. A Flask page shows the live video and the cart.
3. **Done** freezes the order and the bot sends it to Telegram.
4. **Confirm Payment** saves the sale, then sends the receipt as JPG and PDF.

## Setup

```bash
pip install ultralytics opencv-python flask requests pillow "python-telegram-bot[job-queue]"
```

1. Create a bot with [@BotFather](https://t.me/BotFather) and get your numeric ID from [@userinfobot](https://t.me/userinfobot).
2. Fill in `scripts/transaction/config.json`:
   ```json
   {
     "telegram_bot_token": "YOUR_BOT_TOKEN",
     "telegram_owner_id": "YOUR_NUMERIC_ID",
     "flask_server": "http://localhost:5000"
   }
   ```
3. Run each in its own terminal:
   ```bash
   python3 scripts/detect_web_v3.py
   python3 scripts/transaction/bot.py
   ```
4. Send `/start` to your bot once, then open http://localhost:5000.

## Settings

Everything is at the top of `scripts/detect_web_v3.py`.

| Setting | What it does |
|---|---|
| `CAMERA_SOURCE` | Webcam number (`0` is the first one) |
| `CONF_THRESHOLD` | Minimum confidence to count a product |
| `CLASS_MIN_CONF` | Stricter confidence for a product that gives false hits |
| `FRAMES_TO_ADD` | How steady a product must be before it is added |
| `PRODUCTS` | Class names, display names and prices |

Grey boxes on the video are detections that were ignored. Green boxes are counted.

## Training your own model

1. Record video of each product and extract frames.
2. Add lighting variation with `scripts/augment.py`.
3. Label in Roboflow and export as **YOLOv8** format (it works with YOLO11).
4. Train: `yolo train model=yolo11s.pt data=data.yaml epochs=200`
5. To add products later, start from your old weights: `model=best.pt`.

Keep the number of images per product about equal, or the model will favour the biggest class.

## Built with

YOLO11 (Ultralytics), OpenCV, Flask, python-telegram-bot, Pillow, SQLite, Roboflow
