import cv2
import pathlib
import platform
import sys


from importlib.metadata import distributions

from ultralytics import YOLO


from yolo_model_test import (
    DATASET_DIR,
    MODELS_DIR,
)

from yolo_model_test.version import __version__
from yolo_model_test.utils.scaling import display_scaled


def test_model():
    """
    test_model
    :return:
    """
    print(f'YOLO MODEL TEST v{__version__}')
    print(f'Python v{sys.version}')
    print(f'OS: {platform.platform()}')
    print(f'Machine: {platform.machine()}')

    print('\nPackages:')
    print('*' * 80)
    for dist in distributions():
        print(f"{dist.metadata['Name']}=={dist.version}")
    print('*' * 80)

    model_path = MODELS_DIR.joinpath('yolov8n_127_of_500eps_800_cached.pt')
    model = YOLO(model_path.absolute())

    test_images = []

    dataset_path = DATASET_DIR.joinpath('sessions/a_1735507886')
    dataset = [
        pathlib.Path(img) for img in
        list(dataset_path.glob('*.jpg'))
    ]
    test_images.extend(dataset)

    for img in test_images:
        results = model(img, conf=.4)

        res_plotted = results[0].plot()

        img_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
        display_scaled(img_rgb, 50, img.name, blocking=True)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    test_model()
