import configparser
import os


def _find_repo_root(start=None):
    path = os.path.abspath(start or os.getcwd())
    while not os.path.isfile(os.path.join(path, "config.ini")):
        parent = os.path.dirname(path)
        if parent == path:
            raise FileNotFoundError("config.ini not found in any parent directory")
        path = parent
    return path


def get_paths(start=None):
    root = _find_repo_root(start)
    config = configparser.ConfigParser()
    config.read(os.path.join(root, "config.ini"))
    return {key: os.path.join(root, value) for key, value in config["paths"].items()}
