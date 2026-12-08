# Virtual Mart

AI-powered checkout for small retail shops. A webcam detects the products placed on the counter, a web screen shows the live cart, and the owner confirms payment. A receipt is then generated as JPG and PDF.

## Features

- **Real-time product detection** using a custom-trained YOLO11s model (6 products)
- **Stable cart**: a product is added or removed only after it has been seen consistently over several frames, so a single bad frame does not change the order
- **False-detection filters**: per-product confidence thresholds, minimum box size, and one label per object
- **Frozen orders**: the cart is locked when the cashier presses Done, so moving items afterwards does not change the total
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

1. The webcam watches the counter and YOLO11 detects the products.
2. The counter screen shows the live video and the cart.
3. The cashier presses **Done**. The order is frozen.
4. The owner confirms payment. The sale is saved and the receipt is generated.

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
        └── receipt.py                     # receipt generator
```

## Requirements

- Python 3.10 or newer
- A webcam

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/virtual-mart.git
cd virtual-mart
pip install -r requirements.txt
```

## Usage

```bash
python3 scripts/detect_web_v3.py
```

1. Open http://localhost:5000 on the counter screen.
2. Place products on the counter. They appear in the cart automatically.
3. Press **Done** to freeze the order.
4. After payment is confirmed, the receipt is saved to the `Receipt/` folder.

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
| A product is not detected | Lower `CONF_THRESHOLD` slightly, or set `IMAGE_SIZE = 640` |

## Status

Work in progress. The detection model is still being improved with a larger and more balanced dataset.

## Tech stack

YOLO11 (Ultralytics) · OpenCV · Flask · Pillow · SQLite · Albumentations · Roboflow
