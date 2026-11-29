"""Use the same preparation and fixed splits as existing architectures."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reconstructed_runtime.networks import load_reference
_reference = load_reference('matching_reference_data', 'data.py')
globals().update({k: v for k, v in vars(_reference).items() if not k.startswith('_')})
