"""Preset static matching examples for the panel and API."""
import math

from core import LABELS, MODEL_IDS


def make_demo():
    run_id = "demo-static-matching"
    records = [{"sample_id": "1", "mag": -3.8, "deg": -127.2},
               {"sample_id": "2", "mag": -2.4, "deg": -117.6}]
    # Preset example actions; no model inference is performed here.
    actions = [(50.10,39.20,.055),(51.30,39.35,.052),(52.70,39.15,.061)]
    predictions = []
    for record in records:
        for index, model_id in enumerate(MODEL_IDS):
            l1,l2,amplitude=actions[index]
            predictions.append({**record, "model_id": model_id, "model_label": LABELS[model_id],
                                "L1": l1+(1.8 if record["sample_id"]=="2" else 0),
                                "L2": l2, "length_unit": "deg",
                                "estimated_matched_mag": amplitude,
                                "estimated_matched_deg": [110.,120.,95.][index],
                                "estimated_matched_real": amplitude*math.cos(math.radians([110.,120.,95.][index])),
                                "estimated_matched_imag": amplitude*math.sin(math.radians([110.,120.,95.][index])),
                                "estimated_reflected_power_ratio": amplitude ** 2,
                                "estimated_return_loss_db": -20 * math.log10(amplitude),
                                "evaluator": "synthetic_preset_not_network", "outside_training_input_box": False,
                                "training_support_distance": None, "performance_source": "synthetic_demo"})
    return {"mode":"demo","run_id":run_id,"magnitude_unit":"db","records":records,
            "predictions":predictions,"estimated_recommendations":[min((r for r in predictions if r["sample_id"]==record["sample_id"]),key=lambda r:r["estimated_reflected_power_ratio"]) for record in records],
            "metadata":[],"evaluation_model":"synthetic_preset_not_network",
            "notice":"合成示例使用预设的支节长度和匹配后反射系数。"}
