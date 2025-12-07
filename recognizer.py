import argparse
import pathlib
import re

import cv2
import numpy as np
import pytesseract
from ultralytics import YOLO
import imutils
from typing import Iterator

EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
MODE_DIR = 'dir'
MODE_FILE = 'file'

RECIPE_YOLO = 'yolo'
RECIPE_CANNY = 'canny'


def parse_cmd() -> tuple[str, str, str, int]:
    parser = argparse.ArgumentParser()
    parser.add_argument('--recipe', help='Recipe: yolo or canny', default='yolo')
    parser.add_argument('--file', help='One photo path')
    parser.add_argument('--dir', help='Directory of photos path')
    parser.add_argument('--show_timeout', help='Timeout of showing contoured photo', default=0, type=int)
    args = parser.parse_args()

    if args.recipe not in [RECIPE_YOLO, RECIPE_CANNY]:
        raise RuntimeError('Invalid --recipe.')

    if args.file and args.dir:
        raise RuntimeError('Both --file and --dir are set. Please set only one.')

    if args.show_timeout < 0:
        raise RuntimeError('Invalid --show_timeout.')

    if args.file:
        return args.recipe, MODE_FILE, args.file, args.show_timeout,
    elif args.dir:
        return args.recipe, MODE_DIR, args.dir, args.show_timeout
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


def canny_cut_plate(source: cv2.typing.MatLike, timeout: int) -> cv2.typing.MatLike | None:
    """
    (распознавание с помощью по контурам Canny).
    """
    gray = cv2.cvtColor(imutils.resize(source, width=600), cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)  # сглаживание с сохранением краев
    gray = cv2.equalizeHist(gray)  # улучшение контраста

    contoured = cv2.Canny(gray, 30, 200)
    contours, _ = cv2.findContours(contoured, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    plate_contour = None
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.018 * peri, True)
        if len(approx) == 4:
            plate_contour = approx
            # used first only
            break

    if plate_contour is None:
        return None

    x, y, w, h = cv2.boundingRect(plate_contour)
    plate_img = gray[y:y + h, x:x + w]

    _, plate_img = cv2.threshold(plate_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return plate_img


def yolov8_cut_plate(source: cv2.typing.MatLike, timeout: int) -> cv2.typing.MatLike | None:
    """
    Распознаёт номер автомобиля на изображении с помощью YOLOv8 + OCR
    """
    results = yolo_model(source, verbose=False)[0]
    if len(results.boxes) == 0:
        return None

    # used first only
    box = results.boxes.data[0]
    x1, y1, x2, y2, score, cls = box
    if score < 0.5:
        return None  # слишком низкая уверенность

    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))

    plate_img = photo[y1:y2, x1:x2]
    if plate_img.size == 0:
        return None

    plate_img = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    plate_img = cv2.bilateralFilter(plate_img, 11, 17, 17)

    _, plate_img = cv2.threshold(plate_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return plate_img


if __name__ == '__main__':
    recipe, mode, path, show_timeout = '', '', '', 0

    try:
        recipe, mode, path, show_timeout = parse_cmd()
    except RuntimeError as e:
        print(e)
        exit(1)

    yolo_model = YOLO("license_plate_detector.pt")
    recognizer = canny_cut_plate if recipe == RECIPE_CANNY else yolov8_cut_plate

    for path in find_files(mode, path):
        try:
            photo = cv2.imread(str(path))
            if photo is None:
                print(f'{path} -> failed to open')

            plate = recognizer(photo, show_timeout)
            if plate is None:
                print(f'{path} -> plate not found')
                continue

            if show_timeout > 0:
                cv2.imshow('masked', plate)
                cv2.waitKey(show_timeout * 1000)

            text = pytesseract.image_to_string(plate, config="--psm 8", lang='rus')
            if text is None:
                print(f'{path} -> number not recognized')
                continue

            # Filtering
            number = re.sub(r'[^А-ЯA-Z0-9]', '', text.upper())
            print(f'{path} -> "{number}"')
        except RuntimeError as e:
            print(e)
