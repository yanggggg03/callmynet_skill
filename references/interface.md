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

## HTTP API

默认服务地址：`http://127.0.0.1:8765`。

| 请求 | 功能 |
| --- | --- |
| GET /api/health | 服务版本、模型 ID、权重状态和评估器 |
| POST /api/read-input | 读取预测 Excel/CSV |
| POST /api/predict | 生成候选并用共用响应代理评分 |
| POST /api/export | 导出结果包，返回 XLSX 二进制 |
| POST /api/training/start | 启动训练任务 |
| GET /api/training/status | 查看状态、日志和权重位置 |
| POST /api/training/cancel | 取消训练 |
| POST /api/training/activate | 启用成功任务的权重 |
| GET /api/templates/input.xlsx | 预测输入模板 |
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

将预测响应提交给 `/api/export`，可下载包含模型预测结果、预计推荐和说明的 Excel 文件。

## GitHub Pages

[在线页面](https://yanggggg03.github.io/callmynet_skill/)通过 GitHub Pages 托管，训练和预测仍需本地后端。面板未连接服务时不能运行模型。

从在线页面访问本地服务，在服务配置中添加：

```json
"allowed_origins": ["https://yanggggg03.github.io"]
```

随后在“连接设置”填写本地服务地址。若浏览器限制跨站本地网络访问，直接使用本地面板。公网使用还需部署 Python 后端及访问控制。
