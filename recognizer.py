import argparse
import pathlib
import re

import cv2
import numpy as np
import pytesseract
import imutils
from typing import Iterator

EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
MODE_DIR = 'dir'
MODE_FILE = 'file'


def parse_cmd() -> tuple[str, str]:
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', help='One photo path')
    parser.add_argument('--dir', help='Directory of photos path')
    args = parser.parse_args()

    if args.file and args.dir:
        raise RuntimeError('Both --file and --dir are set. Please set only one.')

    if args.file:
        return MODE_FILE, args.file
    elif args.dir:
        return MODE_DIR, args.dir
    else:
        raise RuntimeError('Please set --file or --dir.')


def find_files(selected_mode: str, selected_path: str) -> Iterator[pathlib.Path]:
    if selected_mode == MODE_FILE:
        yield pathlib.Path(selected_path)
    elif selected_mode == MODE_DIR:
        for file in pathlib.Path(selected_path).iterdir():
            if file.suffix.lower() in EXTENSIONS:
                yield file
    else:
        raise RuntimeError('Invalid mode.')

def canny_recognize_number(photo_path: pathlib.Path) -> str | None:
    """
    Распознавание с помощью Canny.
    """
    photo = cv2.imread(str(photo_path))
    if photo is None:
        raise RuntimeError('Failed to open image')

    photo = imutils.resize(photo, width=600)
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)  # сглаживание с сохранением краев
    gray = cv2.equalizeHist(gray)  # улучшение контраста

    contoured = cv2.Canny(photo.copy(), 30, 200)
    contours, _ = cv2.findContours(contoured, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    number_contour = None
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.018 * peri, True)
        if len(approx) == 4:
            number_contour = approx
            break

    if number_contour is None:
        return None

    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    x, y, w, h = cv2.boundingRect(number_contour)
    cut = gray[y:y+h, x:x+w]

    text = pytesseract.image_to_string(cut, config='--psm 8')

    # Убираем лишние символы
    text = re.sub(r'[^A-Z0-9]', '', text.upper())
    if len(text) == 0:
        return None

    return text


if __name__ == '__main__':
    mode, path = '', ''

    try:
        mode, path = parse_cmd()
    except RuntimeError as e:
        # print(e)
        # exit(1)
        pass

    mode = MODE_DIR
    path = './examples/'

    for path in find_files(mode, path):
        try:
            number = canny_recognize_number(path)
            print(f'{path} -> "{number}"')
        except RuntimeError as e:
            print(e)
