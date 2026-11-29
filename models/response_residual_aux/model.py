MODEL_NAME = "response_residual_aux"
from networks import build

def Model(**config):
    return build(MODEL_NAME, config)
