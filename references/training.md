# 训练与模型扩展

数据列和面板操作见 [README](../README.md)，预测及波形接口见 [interface.md](interface.md)。

## 启动训练

`POST /api/training/start` 接收上传文件名、Base64 文件内容和训练配置：

```json
{
  "filename": "training.csv",
  "content_base64": "<文件内容的 Base64>",
  "models": [
    {"id": "mlp_a", "type": "residual_mlp", "label": "MLP A"},
    {"id": "flow_b", "type": "conditional_flow", "label": "Flow B"}
  ],
  "magnitude_unit": "db",
  "matched_magnitude_unit": "linear",
  "parameters": {
    "epochs": 150,
    "surrogate_epochs": 100,
    "patience": 25,
    "batch_size": 128,
    "seed": 42,
    "device": "cpu"
  }
}
```

接口返回 202，任务在后台运行。`models` 支持 1～16 项，类型可重复，ID 须唯一：以小写字母开头，最多 64 位，仅含小写字母、数字和下划线。五类内置网络见下表。

其他参数包括 `width`、`blocks`、`layers`、`fourier_features`、`fourier_scale`、`surrogate_width`、`lr`、`response_weight`、`threads` 和 `candidates`，校验规则见 `scripts/training_service.py`。

| 请求 | 正文 | 功能 |
| --- | --- | --- |
| GET /api/training/status | — | 当前或最近任务、阶段、进度、日志和权重路径 |
| POST /api/training/cancel | `{}` | 终止当前任务 |
| POST /api/training/activate | `{"job_id":"任务编号"}` | 启用完整成功任务的模型列表 |

训练与推理互斥。刷新面板可继续查看状态；服务重启后，未完成任务标记为 `interrupted`，不自动续训。取消或失败保留现有活动配置。

## 数据与产物

初始幅值和匹配后幅值分别声明单位，准备器统一转换为线性幅值。一个任务只生成一份 `prepared.npz`，所有模型共用固定分组划分，比例约为训练 70%、验证 15%、测试 15%。实际行数取决于实验组；同一轨迹的增强样本不应作为独立实测测试数据。

```text
runs/training/<任务编号>/
  prepared.npz
  training_linear.csv
  training.log
  job.json
  <模型ID>/
    best.pt
    history.json
    training_summary.json
```

每个检查点包含结构配置、逆向网络、响应代理、标准化、单位与训练指纹。启用任务时写入基础配置旁的 `*.active.local.json`，旧任务和基础配置保留。

## 网络设计

| type | 方法 |
| --- | --- |
| residual_mlp | 残差 MLP |
| fourier_resmlp | Fourier 特征与残差 MLP |
| conditional_flow | 条件 Flow 多候选生成 |
| mdn_high_reflection | 高反射加权的混合密度网络 |
| response_residual_aux | 响应初值、残差 MLP 集成与辅助匹配任务 |

五类网络均接收同一六列训练表及固定划分，不需要额外提供物理初值。预测输入为初始幅值、相位，输出经共用评估器评分的 L1、L2、匹配后复反射系数。API、波形绑定和 Excel 格式一致；候选数量随网络变化。

### 高反射 MDN

对应 `mdn_scheme1_highL0_focus.pkl` 的三维特征、两层主干和 pi/mu/sigma 输出头。默认 5 个混合分量，保留多解候选和高初始反射加权。候选先包含分量中心，再按固定种子采样，统一评分选优。

本实现将三维输入定义为线性幅值、sin 相位、cos 相位；主干采用 SiLU，归一化电长度采用有界 logistic-normal 混合密度。监督损失为加权负对数似然，高反射权重为 `1 + high_reflection_weight * sigmoid((|Gamma0|-0.85)/0.05)`，另加响应功率正则。原文件的 L0 定义、激活与输出单位不完整，因此这些是本项目明确采用的适配约定。

### 响应初值残差集成

对应 `PhysResidual_MLP_L1L2_MatchAux_model.pkl` 的七维特征、10 个 ReLU MLP、二维残差和二维匹配辅助任务。先在电长度边界内用训练集拟合的响应代理搜索网格初值，再由集成成员修正。

七维输入为缩放 dB 幅值、线性幅值、相位/180、sin 相位、cos 相位和两维归一化初值。各成员独立初始化，损失包含电长度 MSE、辅助复反射系数 MSE 和响应功率正则。残差限制在归一化范围内，最终动作限于训练边界；成员动作、成员均值和初值共同参与评分。

原文件未提供 `L1_phy/L2_phy` 公式和完整输出解释，本实现用响应搜索替代物理初值，并将辅助目标定义为匹配后复反射系数。两类网络均重新训练，不载入原 PKL 权重；新实现位于 `models/reconstructed_runtime/`。

| 新增参数 | 默认 | 范围 |
| --- | ---: | --- |
| mdn_components | 5 | 整数 1～32 |
| high_reflection_weight | 2 | 0～100 |
| ensemble_size | 10 | 整数 1～16 |
| baseline_grid | 9 | 每轴整数 2～33 |
| residual_limit | 0.25 | 大于 0 且不超过 1 |
| aux_weight | 0.2 | 0～100 |

参数放在训练请求的 `parameters` 中，面板也提供对应控件。`width` 控制新网络隐藏层宽度。要比较五类网络，在同一任务中添加五类，完成后启用该任务。

## 注册网络

在基础配置中添加本地运行目录：

```json
"model_types": [
  {"id": "my_network", "label": "我的网络", "runtime_dir": "models/my_network"}
]
```

相对路径按项目根目录解析。目录须提供 `data.py`、`engine.py`、`model.py`，实现以下协议：

1. 使用 `measured-double-stub-v1` 数据格式，保留共享准备器生成的 `x/y/after`、`groups`、`row_ids` 和三份划分索引。
2. `engine.train(args)` 接收 `training_service.parameters` 定义的参数，在 `args.output` 写入 `best.pt`、`history.json` 和含 `best_epoch` 的 `training_summary.json`。
3. `engine.Predictor(checkpoint, device)` 提供 `ck`、`mean/std`、`low/span`、`context_min/max`，以及 `forward(context, normalized_lengths)`、`support_distance`、`candidates(x, count, seed)`。`candidates` 返回与内置实现一致的六元组，第三项为每个样本的候选电长度。
4. 提供 `data.to_complex(magnitude, phase, unit)`、`engine.initialize(seed, threads, device)` 和 `engine.tensor(array, device)`。检查点保留 `metadata`、`bounds`、`data_sha256`、`best_epoch` 和 `training_args`。
5. 响应代理输出同一测量参考面的复反射系数，候选统一由选定评估器评分。不同物理量需先适配，已有 `.pt` 文件须满足该协议才能使用。

注册后刷新面板即可选择新类型。额外依赖安装到服务使用的 Python 环境中。每个模型在独立子进程加载，避免同名模块冲突；浏览器只能选择已注册类型。
