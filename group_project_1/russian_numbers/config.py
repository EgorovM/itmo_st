import os

DEFAULT_DATA_ROOT = (
    "/home/jovyan/shared-longhorn/michil-exp/kaggle-russian-numbers-data"
)


def data_root() -> str:
    return os.environ.get("KAGGLE_NUMBERS_DATA", DEFAULT_DATA_ROOT)
