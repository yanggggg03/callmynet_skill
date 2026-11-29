from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reconstructed_runtime.engine import make_runtime, initialize, tensor
train, Predictor = make_runtime("response_residual_aux")
