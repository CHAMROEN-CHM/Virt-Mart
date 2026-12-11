# Virtual Mart

AI-powered checkout for small retail shops. A webcam detects the products placed on the counter, a web screen shows the live cart, and the cashier takes payment with a **Pay** button on the same screen. The receipt is generated straight away.

## Features

- **Real-time product detection** using a custom-trained YOLO11s model (6 products)
- **Stable cart**: a product is added or removed only after it has been seen consistently over several frames, so a single bad frame does not change the order
- **False-detection filters**: per-product confidence thresholds, minimum box size, and one label per object
- **Frozen orders**: the cart is locked when the cashier presses Done, so moving items afterwards does not change the total
- **Pay on the counter screen**: one click saves the sale and creates the receipt
- **Receipts** generated as JPG and PDF, shown on screen with Download PDF and Print links
- **Sales history** stored in a local SQLite database
- **Local only**: the web server listens on `127.0.0.1`

## Supported products

| Model class | Display name | Price |
|---|---|---|
| `CH-Peach-Tea` | CH Peach Tea | $0.75 |
| `Coca-Cola` | Coca Cola | $0.50 |
| `Dasani` | Dasani | $0.25 |
| `V-Cola` | V Cola | $0.75 |
| `V-Water` | V Water | $0.25 |
| `V-lemon-Tea` | V Lemon Tea | $0.75 |

Names and prices are defined in the `PRODUCTS` dictionary in `scripts/detect_web_v3.py`.

## Project structure

```
Virt-Mart/
├── README.md
├── requirements.txt
├── backend/
│   └── db/
│       └── customers.db          # SQLite sales history (created automatically)
├── models/
│   └── weights/                  # base YOLO11 weights used as a training start (yolo11s.pt, yolo11s-pose.pt)
├── runs/
│   └── detect/
│       ├── train-v1/
│       │   └── weights/
│       │       └── best.pt       # model version 1
│       └── train-v2/ ...         # newer versions are added here (see "Model versions")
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

## How to use

Start the program from anywhere:

```bash
python3 scripts/detect_web_v3.py
```

Then:

1. Open http://localhost:5000 on the counter screen. You should see the live camera picture.
2. Place products on the counter. Each one is added to the cart after it has been detected steadily for a moment.
3. Press **Done** when the customer has finished. The order is frozen. Use **Back to scanning** if something needs to change.
4. Press **Pay** when the customer has paid. The sale is saved and the receipt is created.
5. Download or print the receipt from the screen. The files are also saved in `Receipt/`.
6. Take the products off the counter. The screen clears and is ready for the next customer.

If the receipt cannot be created, the payment is still saved. The screen shows the error and a **Retry receipt** button. Retrying, or pressing Pay twice, never records the sale twice.

Stop the program with `Ctrl+C` in the terminal.

### Reading the video

| Box colour | Meaning |
|---|---|
| **Green** | Detected and counted in the cart |
| **Grey** | Detected but ignored (too weak or too small). Useful when tuning the settings |

## Settings

All settings are at the top of `scripts/detect_web_v3.py`.

| Setting | Default | Description |
|---|---|---|
| `CAMERA_SOURCE` | `0` | Webcam index. Try `1` or `2` if the camera does not open. A stream address or video file path also works |
| `CONF_THRESHOLD` | `0.65` | Minimum confidence for a detection to count |
| `CLASS_MIN_CONF` | `{}` | Stricter threshold for a product that gives false detections, for example `{"Dasani": 0.85}` |
| `MIN_BOX_AREA` | `0.02` | Minimum box size as a fraction of the frame |
| `MIN_BOX_SIDE` | `0.10` | Minimum box width and height as a fraction of the frame |
| `FRAMES_TO_ADD` | `6` | Consecutive detections needed before a product is added |
| `FRAMES_TO_REMOVE` | `6` | Consecutive misses needed before a product is removed |
| `IMAGE_SIZE` | `480` | Inference size. Use `640` if products are missed |
| `SHOW_REJECTED` | `True` | Draw ignored detections in grey, to help with tuning |
| `PAID_SCREEN_SECONDS` | `2` | Minimum time the Payment Confirmed screen stays before clearing |
| `PRODUCT_MODEL_PATH` | `runs/detect/train-v1/weights/best.pt` | The model the counter loads. Change it to switch to a newer version (see **Model versions**) |

Receipt look (store name, colours, tax) is set at the top of `scripts/transaction/receipt.py`.

## Database

Every checkout is stored in a local SQLite file, `backend/db/customers.db`. It is created automatically the first time the program starts, so you never need to set it up.

### Table: `transactions`

| Column | Type | Description |
|---|---|---|
| `id` | integer | Row number (automatic) |
| `session_id` | text | Unique id of the order |
| `items_json` | text | The products as JSON: `{"Coca Cola": {"qty": 2, "price": 0.5}}` |
| `total` | real | Order total |
| `timestamp` | text | Local date and time, `YYYY-MM-DD HH:MM:SS` |
| `status` | text | `paid` or `cancelled` |

Only orders with status `paid` count towards sales.

### Viewing the data

The file is binary, so `cat` shows unreadable characters. Use one of these instead:

```bash
sqlite3 -header -column backend/db/customers.db \
  "SELECT id, timestamp, status, total, items_json FROM transactions;"
```

Without the `sqlite3` tool, Python can do the same:

```bash
python3 -c "
import sqlite3
con = sqlite3.connect('backend/db/customers.db')
for row in con.execute('SELECT id, timestamp, status, total, items_json FROM transactions'):
    print(row)
"
```

The free app [DB Browser for SQLite](https://sqlitebrowser.org/) opens the file as a spreadsheet.

### Useful queries

```sql
-- Revenue per day
SELECT date(timestamp) AS day, COUNT(*) AS orders, ROUND(SUM(total), 2) AS revenue
FROM transactions WHERE status = 'paid' GROUP BY day ORDER BY day DESC;

-- Today's paid orders
SELECT id, timestamp, total FROM transactions
WHERE status = 'paid' AND date(timestamp) = date('now', 'localtime');
```

Today's summary (number of orders, revenue and best-selling products) is also available at http://localhost:5000/api/sales/today while the program is running.

### Backup and reset

```bash
# Backup
cp backend/db/customers.db backend/db/customers-backup.db

# Start with an empty history (stop the program first)
rm backend/db/customers.db
```

The program creates a new empty database on the next start. Receipts in `Receipt/` are separate files and are not deleted. Receipt numbers are counted from the files in that folder, so do not delete single receipts from the middle of the list, or a new receipt could overwrite an existing one.

The database and the receipts hold sales data. Keep `backend/db/*.db` and `Receipt/` out of Git.

## Training your own model

1. Record a video of each product, put it in `dataset/raw_videos/` (the file name is the class name), and extract the frames:
   ```bash
   python3 scripts/extract_frames.py
   ```
2. Label the images in [Roboflow](https://roboflow.com) and export in **YOLOv11** format.
3. Train, for example on Google Colab:
   ```bash
   yolo train model=yolo11s.pt data=data.yaml epochs=200
   ```
4. Save the new `best.pt` as a **new model version** (see [Model versions](#model-versions)) and point `PRODUCT_MODEL_PATH` at it.
5. Add every class name and its price to `PRODUCTS`. A class with no price is ignored.

Tips for a model that works on the counter:
- Record the training videos with **the same camera, on the same counter**, in the same lighting.
- Keep the number of images per product roughly balanced. A heavily imbalanced dataset makes the model favour the largest class and produces false detections.
- When adding new products, train on the **old and new images together**. Training on the new products alone makes the model forget the old ones.

## Model versions

Each time the model is trained again (more photos, a new product), the result is saved as a new version in its own folder. Old versions stay where they are, so you can go back if a new one works worse.

```
runs/
└── detect/
    ├── train-v1/weights/best.pt    # first model, 6 products
    ├── train-v2/weights/best.pt    # next training
    └── train-v3/weights/best.pt    # and so on
```


### Adding a new product

1. Add the new product's photos to the existing dataset and label them. Keep the old classes in the same order and add the new class **at the end**, so the old class numbers do not change.
2. Update `data.yaml` with the new class list.
3. Train again. Starting from the previous model is faster, and it keeps what it already learned:
   ```bash
   yolo train model=runs/detect/train-v1/weights/best.pt data=data.yaml epochs=100
   ```
   Starting from `yolo11s.pt` gives a clean model, but it takes longer.
4. Save the result as the next version (for example `train-v2`).
5. Add the new class name and its price to `PRODUCTS` in `scripts/detect_web_v3.py`, and point `PRODUCT_MODEL_PATH` at the new version.

### Version log

Keep a short note of what each version was trained on. This table is an example. Fill it in as you train.

| Version | Products | Notes |
|---|---|---|
| `train-v1` | 6 | First model: Peach Tea, Coca-Cola, Dasani, V-Cola, V-Water, V Lemon Tea |
| `train-v2` | | |

Each `best.pt` is about 19 MB. If the repository gets large, keep only the version in use under `runs/` and put older ones in a GitHub Release.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Camera offline` on the counter screen | Change `CAMERA_SOURCE`, and close other apps that use the webcam |
| `[Model] Not found: ...` when starting | The file at `PRODUCT_MODEL_PATH` does not exist. Check the folder name under `runs/detect/` |
| Nothing is detected | Look at the video. Grey boxes mean a filter ignored the product, so lower `CONF_THRESHOLD` or `MIN_BOX_AREA`. No boxes at all means the model does not recognise the picture |
| A product is detected when it is not on the counter | Raise its value in `CLASS_MIN_CONF`, then add more training images |
| A product is not detected | Lower `CONF_THRESHOLD` slightly, or set `IMAGE_SIZE = 640` |
| "Receipt could not be created" after Pay | The payment is saved. Check that `Receipt/` is writable, then press **Retry receipt** |
| `cat customers.db` shows unreadable text | Normal for a database file. See "Viewing the data" |

## Status

Work in progress. The detection model is still being improved with a larger and more balanced dataset recorded on the real counter.

## Tech stack

YOLO11 (Ultralytics) · OpenCV · Flask · Pillow · SQLite · Roboflow
