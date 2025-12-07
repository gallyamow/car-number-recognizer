## car-number-recognizer

Basic functionality to recognize car numbers from a directory of photos or a single photo.

* Simple method: find contours with Canny and recognize via Tesseract.
* Advanced method: find contours with YOLO and recognize via Tesseract.

## Requirements

```sh
pip install -r requirements.txt
```

```sh
# macOS
brew install tesseract
brew install tesseract-lang

# Linux
sudo apt-get install tesseract-ocr tesseract-ocr-rus
```

## Usage

Recognize the number from a single photo:

```sh
python recognizer.py --file=/home/user/photo.jpg --show_timeout=1
```

Recognize numbers from a directory of photos:

```sh
python recognizer.py --dir=/home/user/photos --show_timeout=1
```