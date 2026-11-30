"""Model orchestration and XLSX interchange."""
import base64
import csv
import hashlib
import importlib.util
import io
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from excel_writer import write_workbook
from training_identity import validate_comparison
from model_registry import registry, resolve_model, valid_id

ROOT = Path(__file__).resolve().parents[1]
MODEL_IDS = ("residual_mlp", "fourier_resmlp", "conditional_flow")
LABELS = dict(zip(MODEL_IDS, ("残差 MLP", "Fourier ResMLP", "条件 Flow")))
LABELS.update(mdn_high_reflection="MDN 高反射多解（重构）", response_residual_aux="响应初值残差集成（重构）")
LIMIT_ROWS = 1000


def finite(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是有限数值")
    try:
        number = float(value)
    except (ValueError, TypeError):
        raise ValueError(f"{name} 必须是有限数值") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数值")
    return number


def load_config(path=None):
    path = Path(path or ROOT / "config/models.json").resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    active = path.with_name(path.stem + '.active.local.json')
    if active.is_file():
        selected = json.loads(active.read_text(encoding='utf-8'))
        config.update({key: selected[key] for key in ('models', 'evaluation_model')})
    ids = [m['id'] for m in config['models']]
    if not ids or len(ids) != len(set(ids)) or not all(valid_id(key) for key in ids):
        raise ValueError('模型列表须非空，模型标识须唯一且由小写字母、数字、下划线组成')
    if config["evaluation_model"] not in ids:
        raise ValueError("未知的共用响应评估器")
    config["python_executable"] = config.get("python_executable") or sys.executable
    for model in config["models"]:
        resolve_model(model, config)
        checkpoint = Path(model["checkpoint"]).expanduser()
        model["checkpoint"] = str((ROOT / checkpoint).resolve() if not checkpoint.is_absolute() else checkpoint.resolve())
        if model.get("prepared_data"):
            prepared = Path(model["prepared_data"]).expanduser()
            model["prepared_data"] = str((ROOT / prepared).resolve() if not prepared.is_absolute() else prepared.resolve())
    return config


def status(config):
    return {
        "service": "callmynet-skill", "version": "2.2.0",
        "model_types": [{k: v[k] for k in ('id', 'label')} for v in registry(config).values()],
        "models": [{"id": m["id"], "type": m.get('type', m['id']), "label": m.get("label", LABELS.get(m["id"], m['id'])),
                    "checkpoint": m['checkpoint'],
                    "checkpoint_ready": Path(m["checkpoint"]).is_file()} for m in config["models"]],
        "evaluator": config["evaluation_model"],
        "capability": "static_matching",
    }


def validate_records(records, unit="linear"):
    if unit not in ("linear", "db"):
        raise ValueError("幅值单位只能是 linear 或 db")
    if not isinstance(records, list) or not 1 <= len(records) <= LIMIT_ROWS:
        raise ValueError(f"输入需要 1～{LIMIT_ROWS} 条记录")
    output = []
    for index, row in enumerate(records, 1):
        normalized = {str(key).strip().lower(): value for key, value in row.items()}
        def field(aliases, label):
            matches = [normalized[key] for key in aliases if key in normalized]
            if not matches:
                raise ValueError(f"缺少{label}列，支持的表头：{' / '.join(aliases)}")
            values = [finite(value, f"第{index}条 {label}") for value in matches]
            if any(value != values[0] for value in values[1:]):
                raise ValueError(f"第{index}条存在多个不一致的{label}列，请只保留一列")
            return values[0]
        mag = field(("mag", "mag0"), "幅值")
        deg = field(("deg", "deg0", "meg0"), "相位")
        if (unit == "linear" and not 0 <= mag <= 1) or (unit == "db" and mag > 0):
            raise ValueError("线性反射幅值须在0～1内，dB幅值须≤0")
        output.append({"sample_id": str(index), "mag": mag, "deg": deg})
    return output


def file_rows(payload):
    """Read CSV/XLSX upload; formulas without saved values fail downstream."""
    filename = str(payload.get("filename", "input.csv"))
    content = base64.b64decode(payload["content_base64"], validate=True)
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        try:
            decoded = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            decoded = content.decode("gb18030")
        try:
            dialect = csv.Sniffer().sniff(decoded[:8192], delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.reader(io.StringIO(decoded), dialect))
    elif suffix == ".xlsx":
        import zipfile
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            if sum(v.file_size for v in archive.infolist()) > 100_000_000:
                raise ValueError("工作簿解压后过大")
        spec = importlib.util.spec_from_file_location("matching_xlsx_reader", ROOT / "models/residual_mlp/data.py")
        reader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reader)
        rows = list(reader._xlsx_rows(io.BytesIO(content), payload.get("sheet") or None))
    else:
        raise ValueError("仅支持 .csv 和 .xlsx")
    if not rows:
        raise ValueError("表格为空")
    headers = [str(v).strip() for v in rows[0]]
    if len(headers) != len(set(headers)):
        raise ValueError("表头重复")
    records = [dict(zip(headers, row)) for row in rows[1:] if any(str(v).strip() for v in row)]
    if not records:
        raise ValueError("表格没有数据行")
    return records


def worker(config, model, request):
    command = [config["python_executable"], "-X", "utf8", "-B", str(ROOT / "scripts/model_worker.py")]
    body = {"model_id": model["id"], "checkpoint": model["checkpoint"],
            "runtime_dir": resolve_model(model, config)['runtime_dir'],
            "seed": config.get("seed", 42), "threads": config.get("threads", 2),
            "device": config.get("device", "cpu"), "candidates": config.get("flow_candidates", 32), **request}
    if model.get("prepared_data"):
        body["prepared_data"] = model["prepared_data"]
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    result = subprocess.run(command, input=json.dumps(body), text=True, encoding="utf-8",
                            capture_output=True, timeout=config.get("timeout_seconds", 180), **flags)
    if result.returncode:
        raise ValueError(f"{model.get('label', model['id'])} 推理失败：{result.stderr.strip()[-1800:]}")
    return json.loads(result.stdout)


def run_models(config, request):
    unit = request.get("magnitude_unit", "linear")
    records = validate_records(request.get("records"), unit)
    ids = request.get('model_ids', [m['id'] for m in config['models']])
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids) or any(key not in {m['id'] for m in config['models']} for key in ids):
        raise ValueError('请选择有效且不重复的模型')
    config = dict(config, models=[m for m in config['models'] if m['id'] in ids])
    evaluator_id = request.get('evaluation_model', config['evaluation_model'])
    if evaluator_id not in ids:
        raise ValueError('共用响应评估器须从本次选中的模型中选择')
    config['evaluation_model'] = evaluator_id
    missing = [m.get('label', m['id']) for m in config["models"] if not Path(m["checkpoint"]).is_file()]
    if missing:
        raise ValueError("尚未找到训练权重：" + "、".join(missing) + "。请先完成训练或配置本地权重。")
    generated = []
    for model in config["models"]:
        generated.append(worker(config, model, {"records": records, "magnitude_unit": unit}))
    metadata = [g["metadata"] for g in generated]
    comparison_verification = validate_comparison(metadata) if config.get("require_same_training_data", True) else "disabled_by_configuration"
    if len({m["length_unit"] for m in metadata}) != 1 or any(m["bounds"] != metadata[0]["bounds"] for m in metadata):
        raise ValueError("所选模型的电长度单位或长度范围不一致")
    candidate_sets = [{m["id"]: generated[j]["candidates"][i] for j, m in enumerate(config["models"])} for i in range(len(records))]
    evaluator = next(m for m in config["models"] if m["id"] == config["evaluation_model"])
    scored = worker(config, evaluator, {"mode": "score", "records": records, "magnitude_unit": unit, "candidate_sets": candidate_sets})
    results, provisional = [], []
    for record, per_model in zip(records, scored["evaluated"]):
        for model_id, prediction in per_model.items():
            label = next(m.get('label', model_id) for m in config['models'] if m['id'] == model_id)
            results.append({**record, "model_id": model_id, "model_label": label, **prediction})
        best = min(per_model, key=lambda mid: per_model[mid]["estimated_reflected_power_ratio"])
        provisional.append({**record, "model_id": best, **per_model[best]})
    bundle = {"mode": "inference", "created_at": datetime.now(timezone.utc).isoformat(),
              "magnitude_unit": unit, "records": records, "predictions": results,
              "estimated_recommendations": provisional, "metadata": metadata,
              "evaluation_model": config["evaluation_model"],
              "models": [{k: m.get(k, m['id']) for k in ('id', 'label', 'type')} for m in config['models']],
              "training_comparison_verification": comparison_verification,
              "notice": "按共用响应代理估计的反射功率比，为每个工况推荐最低值对应的方案。"}
    bundle["run_id"] = hashlib.sha256(json.dumps(bundle, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
    return bundle


def export_bundle(bundle):
    predictions = bundle.get("predictions", [])
    if not predictions:
        raise ValueError("请提供待导出的模型预测结果")
    sheets = []
    headers = ("sample_id", "model_id", "mag", "deg", "L1", "L2", "length_unit", "estimated_matched_mag", "estimated_matched_deg", "estimated_matched_real", "estimated_matched_imag", "estimated_reflected_power_ratio", "estimated_return_loss_db", "evaluator", "outside_training_input_box", "training_support_distance")
    sheets.append(("模型预测结果", headers, [[r.get(h) for h in headers] for r in predictions]))
    selected = bundle.get("estimated_recommendations", [])
    sheets.append(("预计推荐", headers, [[r.get(h) for h in headers] for r in selected]))
    notes = {"模式": bundle.get("mode", "inference"), "推理编号": bundle.get("run_id"),
             "输入幅值单位": bundle.get("magnitude_unit", ""), "共用响应评估器": bundle.get("evaluation_model", ""),
             "说明": "estimated 字段为响应代理估计值。demo 模式使用预设示例。",
             "模型记录": bundle.get("metadata", [])}
    notes["主要返回量"] = "匹配后复反射系数：estimated_matched_mag为线性幅值|Γ|，无量纲、非百分比；estimated_matched_deg为相位°；real/imag为实部/虚部。反射功率比为辅助量|Γ|²。"
    sheets.append(("说明", ("项目", "内容"), list(notes.items())))
    memory = io.BytesIO()
    write_workbook(memory, sheets)
    return memory.getvalue()
