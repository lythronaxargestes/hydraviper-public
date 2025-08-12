import pickle as pkl
import os

class BaseStudent:
    def __init__(self):
        pass

    @property
    def feature_set(self):
        raise NotImplementedError

    def fit(self, obss, acts, weights, store):
        raise NotImplementedError

    def predict(self, obss, index=None):
        raise NotImplementedError

    def predict_proba(self, obss, index=None):
        raise NotImplementedError

    def save(self, save_folder, prefix):
        filename = os.path.join(save_folder, f"{prefix}_tree.pkl")
        with open(filename, "wb") as f:
            pkl.dump(self, f)

    @staticmethod
    def load(save_folder, prefix):
        filename = os.path.join(save_folder, f"{prefix}_tree.pkl")
        with open(filename, "rb") as f:
            instance = pkl.load(f)
        return instance

    @classmethod
    def init(cls, config, env):
        raise NotImplementedError

    def visualise(self, path=None, idx=None):
        raise NotImplementedError
