# Virtual Mart

AI-powered checkout for small retail shops. A webcam detects the products placed on the counter, a web screen shows the live cart, and the cashier takes payment with a **Pay** button on the same screen. The receipt is generated straight away.

## Features

- **Real-time product detection** using a custom-trained YOLO11s model
- **Stable cart**: a product is added or removed only after it has been seen consistently over several frames, so a single bad frame does not change the order
- **False-detection filters**: per-product confidence thresholds, minimum box size, and one label per object
- **Frozen orders**: the cart is locked when the cashier presses Done, so moving items afterwards does not change the total
- **Pay on the counter screen**: one click saves the sale and creates the receipt
- **Receipts** generated as JPG and PDF, shown on screen with Download PDF and Print links
- **Sales history** stored in a local SQLite database
- **Local only**: the web server listens on `127.0.0.1`

## How it works

1. The webcam watches the counter and YOLO11 detects the products. They are listed in the cart.
2. The cashier presses **Done**. The order is frozen, and the screen shows **Pay** and **Back to scanning**.
3. The cashier presses **Pay**. The sale is saved to SQLite as paid and the receipt (JPG + PDF) is created in `Receipt/`.
4. The screen shows **Payment Confirmed** with the receipt image and two links: **Download PDF** and **Print**.
5. When the customer takes the products off the counter, the screen is ready for the next customer.

If the receipt cannot be created, the payment is still saved. The screen shows the error and a **Retry receipt** button. Retrying, or pressing Pay twice, never records the sale twice.

## Project structure

```
Virt-Mart/
├── README.md
├── requirements.txt
├── backend/
│   ├── api/
│   └── db/
│       └── customers.db          # SQLite sales history (transactions table)
├── models/
│   └── weights/                  # base YOLO11 weights (yolo11s.pt, yolo11s-pose.pt)
├── runs/
│   └── detect/
│       ├── train/                # older training run
│       └── train-7/
│           └── weights/
│               └── best.pt       # product model used by the counter
├── scripts/
│   ├── detect_web_v3.py          # detection + Flask counter screen
│   ├── extract_frames.py         # turns product videos into training images
│   └── transaction/
│       ├── __init__.py
│       └── receipt.py            # generate_receipt(items, total) -> (jpg, pdf)
└── Receipt/                      # created automatically: Receipt_CUST_001.jpg / .pdf, ...
```

## Requirements

- Python 3.10 or newer
- A webcam

## Installation

```bash
git clone https://github.com/CHAMROEN-CHM/Virt-Mart.git
cd Virt-Mart
pip install -r requirements.txt
```

## Usage

```bash
python3 scripts/detect_web_v3.py
```

1. Open http://localhost:5000 on the counter screen.
2. Place products on the counter. They appear in the cart automatically.
3. Press **Done** to freeze the order. Use **Back to scanning** to change it.
4. Press **Pay** when the customer has paid.
5. Download or print the receipt from the screen. The files are also saved in `Receipt/`.

Today's sales summary is available at http://localhost:5000/api/sales/today.

## Settings

All settings are at the top of `scripts/detect_web_v3.py`.

| Setting | Default | Description |
|---|---|---|
| `CAMERA_SOURCE` | `0` | Webcam index. Try `1` or `2` if the camera does not open |
| `CONF_THRESHOLD` | `0.65` | Minimum confidence for a detection to count |
| `CLASS_MIN_CONF` | `{}` | Stricter threshold for a product that gives false detections |
| `MIN_BOX_AREA` | `0.02` | Minimum box size as a fraction of the frame |
| `MIN_BOX_SIDE` | `0.10` | Minimum box width and height as a fraction of the frame |
| `FRAMES_TO_ADD` | `6` | Consecutive detections needed before a product is added |
| `FRAMES_TO_REMOVE` | `6` | Consecutive misses needed before a product is removed |
| `IMAGE_SIZE` | `480` | Inference size. Use `640` if products are missed |
| `SHOW_REJECTED` | `True` | Draw ignored detections in grey, to help with tuning |
| `PAID_SCREEN_SECONDS` | `2` | Minimum time the Payment Confirmed screen stays before clearing |
| `PRODUCTS` | | Model class name → display name and price |

On the video feed, **green boxes** are counted and **grey boxes** are detected but ignored.

Receipt look (store name, colours, tax) is set at the top of `scripts/transaction/receipt.py`.

## Training your own model

1. Record a video of each product, put it in `dataset/raw_videos/` (the file name is the class name), and extract the frames:
   ```bash
   python3 scripts/extract_frames.py
   ```
2. Label the images in [Roboflow](https://roboflow.com) and export in **YOLOv8** format, which is compatible with YOLO11.
3. Train, for example on Google Colab:
   ```bash
   yolo train model=yolo11s.pt data=data.yaml epochs=200
   ```
4. Copy `best.pt` to `runs/detect/train-7/weights/` or update `PRODUCT_MODEL_PATH`.
5. Add every class name and its price to `PRODUCTS`. A class with no price is ignored.

To add new products later, fine-tune from the existing weights with `model=best.pt`.
Keep the number of images per product roughly balanced. A heavily imbalanced dataset makes the model favour the largest class and produces false detections.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Camera offline` on the counter screen | Change `CAMERA_SOURCE`, and close other apps that use the webcam |
| A product is detected when it is not on the counter | Raise its value in `CLASS_MIN_CONF`, then add more training images |
| A product is not detected | Lower `CONF_THRESHOLD` slightly, or set `IMAGE_SIZE = 640` |
| "Receipt could not be created" after Pay | The payment is saved. Check that `Receipt/` is writable, then press **Retry receipt** |

## Status

Work in progress. The detection model is still being improved with a larger and more balanced dataset.

## Tech stack

YOLO11 (Ultralytics) · OpenCV · Flask · Pillow · SQLite · Roboflow
