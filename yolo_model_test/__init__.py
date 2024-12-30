import pathlib


ROOT_DIR = pathlib.Path(__file__).parent
DATASET_DIR = ROOT_DIR.parent.joinpath('dataset')
MODELS_DIR = ROOT_DIR.parent.joinpath('models')
