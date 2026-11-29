MODEL_NAME = "mdn_high_reflection"
from networks import build

def Model(**config):
    return build(MODEL_NAME, config)
