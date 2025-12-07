## car-number-recognizer

Basic functional to recognize car numbers from directory of photos or one photo.

## Requirements

Required "tesseract" to be installed.

```sh
# macos
brew install tesseract
# linux
sudo apt-get install tesseract-ocr
```

## Usage

Recognize number of one photo:

```sh
python recognizer.py --file=/home/user/photo.jpg
python recognizer.py --dir=/home/user/photos
```