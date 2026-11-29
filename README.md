# CallMyNet

阻抗匹配模型的本地训练与预测工具。支持残差 MLP、Fourier ResMLP、条件 Flow、高反射 MDN 和响应初值残差集成，可通过网页面板、Skill 或 HTTP API 使用。

## 启动

需要 Python 3.10+。在项目目录安装依赖并启动服务：

```bash
python -m pip install -r requirements.txt
python -B scripts/server.py
```

浏览器打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。

Windows 安装依赖后也可双击 `Open-CallMyNet.cmd`。指定 Python 环境：

```powershell
./open_panel.ps1 -Python 'C:\path\to\python.exe'
```

入口会在后台启动或复用服务；关闭网页不会停止服务。日志保存在 `runs/panel/`。

## 训练

在面板中添加模型，上传包含以下六列的 Excel 或 CSV：

| 列名 | 含义 | 单位 |
| --- | --- | --- |
| mag0 | 初始反射系数幅值 | 线性幅值或 dB |
| deg0 | 初始反射相位 | ° |
| L1、L2 | 支节电长度 | ° |
| matched_mag | 调节后的反射系数幅值 | 线性幅值或 dB |
| matched_deg | 调节后的反射相位 | ° |

初始幅值与匹配后幅值的单位分别选择。至少需要 20 条记录、10 个独立输入或实验组，L1、L2 均须有变化。可用 `group_id` 标记实验组，同组数据不会跨训练、验证和测试集。

每次可训练 1～16 个模型，同一网络类型可以重复添加。所有模型使用相同数据划分，各自保存 `best.pt`。训练全部完成后，点击“启用本次权重”。任务保存在 `runs/training/<任务编号>/`，失败或取消不会替换已启用权重。

两类新增模型沿用上述六列输入，预测时同样只需幅值和相位，输出相同的 L1、L2、反射系数及 Excel 字段。MDN 保留混合分布、多候选和高反射加权；残差集成保留初值修正、多 MLP 和辅助匹配任务。两者需重新训练，具体适配见 [网络设计](references/training.md#网络设计)。

## 预测与波形比较

1. 选择已训练模型及一个共用响应评估器。
2. 上传 `mag0、deg0` 两列 Excel/CSV，或输入单条工况，运行预测。批量输入最多 1000 条。
3. 查看 L1、L2 与预计匹配后反射系数，下载结果 Excel。
4. 如需比较动态稳定性，导入同工况下各模型的实测或仿真功率波形。

反射系数由响应代理估计，幅值 `|Γ|` 为线性值，反射功率比为 `|Γ|²`。动态波形需要另行提供，网络本身只处理静态样本。模型比较要求训练数据、划分、单位和电长度边界一致。

## 配置与调用

已有权重可在 `config/models.json` 中配置。面板训练后生成的 `config/models.active.local.json` 优先于基础配置。公开仓库不包含训练数据和权重。

支持本地文件与命令执行的 Agent 可读取 [SKILL.md](SKILL.md) 调用本工具。数据格式和接口见 [接口文档](references/interface.md)，训练参数及模型扩展见 [训练文档](references/training.md)。

服务默认只监听本机。GitHub Pages 提供静态页面，训练和预测仍需运行 Python 后端。

## 测试

```bash
python -B -m unittest discover -s tests -v
```

测试范围见 [测试说明](references/validation.md)。模型精度需用独立实测数据评估。
