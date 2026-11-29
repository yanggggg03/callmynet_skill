# 数据格式与 HTTP API

安装和启动见 [README](../README.md)，训练任务与扩展协议见 [training.md](training.md)。以下路径均相对项目根目录。

## 权重配置

`config/models.json` 定义模型的 `id`、`type`、`label` 和 `checkpoint`。省略 `type` 时按 `id` 查找网络类型。面板启用训练任务后，使用同目录的 `models.active.local.json` 覆盖模型列表和评估器。

| 配置 | 说明 |
| --- | --- |
| python_executable | 留空时复用服务的 Python |
| device | 默认 `cpu` |
| evaluation_model | 共用响应评估器，默认 `residual_mlp` |
| flow_candidates | Flow 候选数，默认 32 |
| seed | 候选采样种子，默认 42 |
| allowed_origins | 允许访问本地 API 的额外页面来源，默认空列表 |

权重路径可使用相对路径。迁移权重时保留训练所用的原始 NPZ；原路径失效时，用模型配置项 `prepared_data` 指向它。

比较模型时，服务先检查检查点记录的 NPZ 哈希。哈希不同则读取各自原始准备文件，核验文件哈希后，比较训练数组、标签、分组、行号、划分、单位及数据配置的内容指纹。文件描述路径不参与比较。所有检查点引用同一 NPZ 哈希时，无需再读取准备文件。

## 预测输入

Excel/CSV 至少包含幅值和相位两列：

```csv
mag0,deg0
0.4,60
0.6,-45
```

表头忽略大小写和首尾空格。幅值支持 `mag0`、`mag`；相位支持 `deg0`、`deg`、`meg0`。同类字段并存且数值不同会拒绝读取。

线性幅值范围为 0～1，dB 幅值不大于 0；相位单位为度。`sample_id` 按输入顺序从 1 编号。

`/api/read-input` 负责解析和校验文件，`/api/predict` 负责计算。面板更换文件、单位或输入模式后会清空旧结果。

## 功率波形

上传 Excel/CSV，每批包含所选全部模型在同一工况下的时间序列：

```csv
run_id,sample_id,scenario_id,model_id,time_s,power_w,target_w,source
本次推理编号,1,experiment-001,residual_mlp,0,900,1000,measured
```

| 字段 | 说明 |
| --- | --- |
| run_id | 当前推理返回的批次编号 |
| sample_id | 输入样本序号 |
| scenario_id | 实验或仿真工况编号 |
| model_id | 本次选择的模型 ID，与配置或训练任务一致 |
| time_s | 时间，秒；非负且每个模型内唯一 |
| power_w | 净输入功率，W；非负 |
| target_w | 固定目标功率，W；大于 0 |
| source | `measured`、`simulation` 或 `demo` |

同批模型必须使用相同的目标、时间网格和数据来源。独立波形比较可以自定 `run_id`，验证预测结果时必须匹配当前批次和样本。`demo` 仅用于合成示例。

可选列 `incident_power_w`、`reflected_power_w` 必须同时覆盖全部采样，并满足：

```text
0 ≤ reflected_power_w ≤ incident_power_w
power_w = incident_power_w - reflected_power_w
```

这些量须来自同一测量参考面；净输入功率不等同于考虑装置损耗后的实际吸收功率。

通过 `options.evaluation_start_s`、`options.evaluation_end_s` 设置共同评估窗口，例如脉冲的有功率区间。程序保留完整曲线，不自动插值或裁剪时间轴。

默认取评估窗口最后 40% 为稳态段，计算 CV、峰峰值、目标误差和漂移；后三者按目标功率归一化。漂移为线性回归斜率乘稳态时长。超调与调节时间在整个评估窗口计算。各项指标与阈值之比的均值作为评分，越低越好。仅全部阈值通过的方案参与选优；无达标方案时 `winner=null`。

内置示例参考《ICRF 阻抗匹配反馈控制系统的设计与实现》图 3.41、3.42 的脉冲形态，采用约 20 kW 平台和 1.00～5.95 秒评估窗口。示例由预设参数生成，不是论文原始数据或模型性能记录。

## HTTP API

默认服务地址：`http://127.0.0.1:8765`。

| 请求 | 功能 |
| --- | --- |
| GET /api/health | 服务版本、模型 ID、权重状态和评估器 |
| POST /api/read-input | 读取预测 Excel/CSV |
| POST /api/predict | 生成候选并用共用响应代理评分 |
| POST /api/analyze-waveforms | 检查波形、计算指标和选优 |
| POST /api/export | 导出结果包，返回 XLSX 二进制 |
| POST /api/training/start | 启动训练任务 |
| GET /api/training/status | 查看状态、日志和权重位置 |
| POST /api/training/cancel | 取消训练 |
| POST /api/training/activate | 启用成功任务的权重 |
| GET /api/templates/input.xlsx | 预测输入模板 |
| GET /api/templates/waveforms.xlsx | 波形模板 |
| GET /api/demo | 合成示例结果 |

预测请求：

```json
{
  "magnitude_unit": "linear",
  "records": [{"mag": 0.4, "deg": 60}],
  "model_ids": ["residual_mlp", "conditional_flow"],
  "evaluation_model": "residual_mlp"
}
```

模型 ID 以 `/api/health` 或训练任务返回值为准。至少选择一个模型，评估器须在选择范围内。

响应含 `run_id`、`records`、`models`、`predictions`、`estimated_recommendations` 和 `metadata`。每条预测包括 `sample_id`、`model_id`、`L1`、`L2`、`length_unit`、`evaluator` 以及以下估计量：

| 字段 | 含义 |
| --- | --- |
| estimated_matched_mag | 线性反射系数幅值 |
| estimated_matched_deg | 相位，° |
| estimated_matched_real / estimated_matched_imag | 复反射系数分量 |
| estimated_reflected_power_ratio | 幅值平方 |

波形分析请求示意：

```json
{
  "source": "measured",
  "expected_run_id": "当前推理编号",
  "model_ids": ["residual_mlp"],
  "options": {"max_cv_pct": 2, "max_error_pct": 2},
  "rows": [
    {"run_id": "当前推理编号", "sample_id": "1", "scenario_id": "case-1",
     "model_id": "residual_mlp", "time_s": 0, "power_w": 1000,
     "target_w": 1000, "source": "measured"}
  ]
}
```

示意只列一行，实际须提供完整时间序列及全部所选模型。文件上传可用 `filename`、`content_base64` 替代 `rows`。响应含 `metrics`、`waveforms`、`winner`、`selection_status` 和 `settings`。将响应放入预测包的 `waveform_analysis` 字段，再提交给 `/api/export`。

反射系数来自共用响应代理。功率波形用于评估动态稳定性，不能替代新的反射幅相测量。

## GitHub Pages

[在线页面](https://yanggggg03.github.io/callmynet_skill/)通过 GitHub Pages 托管，训练和预测仍需本地后端。面板未连接服务时不能运行模型。

从在线页面访问本地服务，在服务配置中添加：

```json
"allowed_origins": ["https://yanggggg03.github.io"]
```

随后在“连接设置”填写本地服务地址。若浏览器限制跨站本地网络访问，直接使用本地面板。公网使用还需部署 Python 后端及访问控制。
