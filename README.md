# Virtual Mart

AI-powered checkout for small retail shops. A webcam detects the products placed on the counter, a web screen shows the live cart, and the owner confirms payment through Telegram. A receipt is then generated as JPG and PDF.

## Features

- **Real-time product detection** using a custom-trained YOLO11s model (6 products)
- **Stable cart**: a product is added or removed only after it has been seen consistently over several frames, so a single bad frame does not change the order
- **False-detection filters**: per-product confidence thresholds, minimum box size, and one label per object
- **Frozen orders**: the cart is locked when the cashier presses Done, so moving items afterwards does not change the total
- **Telegram payment confirmation** with Confirm and Cancel buttons, plus a `/sales` daily summary
- **Receipts** generated as JPG and PDF
- **Sales history** stored in a local SQLite database
- **Local only**: the web server listens on `127.0.0.1`

## Supported products

| Class | Display name | Price |
|---|---|---|
| CH-Peach-Tea | CH Peach Tea | $0.75 |
| Coca-Cola | Coca Cola | $0.50 |
| Dasani | Dasani | $0.25 |
| V-Cola | V Cola | $0.75 |
| V-Water | V Water | $0.25 |
| V-lemon-Tea | V Lemon Tea | $0.75 |

Prices are defined in the `PRODUCTS` dictionary in `scripts/detect_web_v3.py`.

## How it works

```
Webcam ──► YOLO11 detection ──► Flask counter screen ──► [Done]
                                                            │
Receipt (JPG + PDF) ◄── [Confirm Payment] ◄── Telegram bot ◄┘
```

1. The webcam watches the counter and YOLO11 detects the products.
2. The counter screen shows the live video and the cart.
3. The cashier presses **Done**. The order is frozen and sent to the owner on Telegram.
4. The owner presses **Confirm Payment**. The sale is saved and the receipt is sent.

## Project structure

```
Virt_Mart/
├── requirements.txt
├── README.md
├── runs/detect/train-7/weights/best.pt    # trained model
└── scripts/
    ├── detect_web_v3.py                   # camera, detection, web server
    ├── augment.py                         # lighting augmentation for training images
    └── transaction/
        ├── bot.py                         # Telegram bot
        ├── receipt.py                     # receipt generator
        └── config.json                    # bot token and owner ID (do not commit)
```

## Requirements

- Python 3.10 or newer
- A webcam
- A Telegram account

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/virtual-mart.git
cd virtual-mart
pip install -r requirements.txt
```

## Configuration

1. Create a bot with [@BotFather](https://t.me/BotFather) and copy the token.
2. Get your numeric Telegram user ID from [@userinfobot](https://t.me/userinfobot).
3. Create `scripts/transaction/config.json`:

```json
{
  "telegram_bot_token": "YOUR_BOT_TOKEN",
  "telegram_owner_id": "YOUR_NUMERIC_USER_ID",
  "flask_server": "http://localhost:5000"
}
```

> **Never commit `config.json`.** It contains your bot token. Add it to `.gitignore`.

## Usage

Run each command in its own terminal, starting with the detector:

```bash
python3 scripts/detect_web_v3.py
python3 scripts/transaction/bot.py
```

1. Send `/start` to your bot once. Telegram does not allow a bot to message you before this.
2. Open http://localhost:5000 on the counter screen.
3. Place products on the counter and press **Done**.
4. Confirm payment in Telegram. The receipt is sent to the same chat.

Bot commands:

| Command | Description |
|---|---|
| `/start` | Check that the bot is running |
| `/sales` | Today's transactions, revenue and top products |

## Settings

All settings are at the top of `scripts/detect_web_v3.py`.

| Setting | Default | Description |
|---|---|---|
| `CAMERA_SOURCE` | `0` | Webcam index. Try `1` or `2` if the camera does not open |
| `CONF_THRESHOLD` | `0.60` | Minimum confidence for a detection to count |
| `CLASS_MIN_CONF` | `{}` | Stricter threshold for a product that gives false detections |
| `MIN_BOX_AREA` | `0.02` | Minimum box size as a fraction of the frame |
| `FRAMES_TO_ADD` | `6` | Consecutive detections needed before a product is added |
| `FRAMES_TO_REMOVE` | `6` | Consecutive misses needed before a product is removed |
| `IMAGE_SIZE` | `480` | Inference size. Use `640` if products are missed |
| `SHOW_REJECTED` | `True` | Draw ignored detections in grey, to help with tuning |

On the video feed, **green boxes** are counted and **grey boxes** are detected but ignored.

## Training your own model

1. Record video of each product and extract the frames.
2. Add lighting variation: `python3 scripts/augment.py`
3. Label the images in [Roboflow](https://roboflow.com) and export in **YOLOv8** format, which is compatible with YOLO11.
4. Train, for example on Google Colab:
   ```bash
   yolo train model=yolo11s.pt data=data.yaml epochs=200 imgsz=640
   ```
5. Copy `best.pt` to `runs/detect/train-7/weights/` or update `PRODUCT_MODEL_PATH`.

To add new products later, fine-tune from the existing weights with `model=best.pt`.
Keep the number of images per product roughly balanced. A heavily imbalanced dataset makes the model favour the largest class and produces false detections.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Camera offline` on the counter screen | Change `CAMERA_SOURCE`, and close other apps that use the webcam |
| A product is detected when it is not on the counter | Raise its value in `CLASS_MIN_CONF`, then add more training images |
| Bot does not send the order | Make sure `/start` was sent once and `detect_web_v3.py` is running |
| `'NoneType' object has no attribute 'run_repeating'` | Run `pip install "python-telegram-bot[job-queue]"` |
| `invalid literal for int()` on startup | `telegram_owner_id` in `config.json` must be your numeric ID |

## Status

Work in progress. The detection model is still being improved with a larger and more balanced dataset.

## Tech stack

YOLO11 (Ultralytics) · OpenCV · Flask · python-telegram-bot · Pillow · SQLite · Albumentations · Roboflow
