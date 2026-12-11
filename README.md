# MSCalib：车载多传感器联合标定参考程序

**Python 可运行参考版，不是已完成实车认证的生产标定工具。**

输入 ROS1 `.bag`，结合传感器清单中的内参、安装先验与时间字段约定，输出：

1. 各相机/LiDAR 相对 IMU 的候选外参、时间偏移、固定尺度、局部协方差及质量状态；
2. GNSS 天线杆臂与时间偏移；
3. 留出数据、两两传感器验证、残差诊断、图表及中文 Word 验证报告；
4. 算法/代码说明与本仓库源代码。

配置目标为 **IMU + 7 针孔相机 + 4 鱼眼 + 6 LiDAR + 单天线 RTK GNSS**。
只提供 bag 路径时，程序会查找同目录的 `sensors.yaml`。**bag 内没有的相机内参、畸变参数、杆臂先验不能由程序凭空推断。**

## 快速运行

本机已准备好 `.venv`。Windows PowerShell：

```powershell
Set-Location D:\codexEdit\mscalib
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& .\.venv\Scripts\python.exe -m mscalib data\synthetic_1min\synthetic.bag `
  --params config\solver_demo.yaml `
  --output output\my_new_run
```

输出目录必须是新结果目录，程序不会覆盖已有 `calibration.json`。
已生成的一分钟示例 bag 在 [data/synthetic_1min](data/synthetic_1min/)；
其 `sensors.yaml` 只含 CAD 先验，`truth.yaml` 只供运行后的独立误差评估。

在另一台机器安装：

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
& .\.venv\Scripts\python.exe -m pytest -q
```

实测环境：Windows、Python 3.14、NumPy 2.5、SciPy 1.18、OpenCV 5.1、rosbags 0.11。
其他环境需要重新运行测试；ROS2 读取接口继承自 rosbags，但本次只验证了 ROS1。
精确的已测依赖版本列在 [requirements-tested.txt](requirements-tested.txt)。

## 真实 bag 的接入

1. 从 [config/sensors_example.yaml](config/sensors_example.yaml) 创建实际设备清单，修改话题、分辨率、已标定内参、轴向、安装先验和逐点时间字段。
2. 保证 IMU 使用 **rad/s、m/s²**，GNSS 使用 WGS84 经纬度/椭球高及可信协方差；GNSS 速度必须为 ENU。
3. `NavSatStatus` **并不能普遍等同 RTK fixed/float**。修改 `quality.rtk_fixed_status`、`rtk_float_status` 对应真实驱动的状态语义。默认值仅适用于本示例。
4. 当前初始化需要选段起始约一秒静止，以及其后的明显车辆运动、多轴旋转、纹理和静态几何。可通过 `data.time_window` 选择合适片段。
5. 运行：

```powershell
& .\.venv\Scripts\python.exe -m mscalib D:\data\drive.bag `
  --sensors D:\data\actual_sensors.yaml `
  --params config\solver_demo.yaml `
  --output output\actual_drive
```

支持的消息：

| 数据 | 消息 | 关键约定 |
|---|---|---|
| IMU | `sensor_msgs/Imu` | 使用 header 采集时间，不使用 orientation 字段作为真值 |
| GNSS | `sensor_msgs/NavSatFix` | 位置协方差、驱动状态映射 |
| GNSS 速度（可选） | `geometry_msgs/TwistWithCovarianceStamped` | ENU/map/world 坐标及线速度协方差 |
| 相机 | `Image` 或 JPEG/PNG `CompressedImage` | 原始图像支持 mono8、rgb8、bgr8；内参必须匹配分辨率 |
| LiDAR | `PointCloud2` | 标量 x/y/z、逐点时间；大小端和组织化行填充均支持 |

LiDAR 配置示例：`time_field: t`、`time_unit: ns`、`time_reference: relative`。
不支持的编码、缺失话题、零/倒序时间戳或未知协方差会报错，不会用零外参或接收时间掩盖问题。

## 数学和实现约定

- `R_IS, p_IS`：传感器坐标转到 IMU；`x_I = R_IS x_S + p_IS`。
- `t_imu = t_sensor + time_offset_s`。
- Hamilton 四元数顺序 `wxyz`；旋转在右侧更新，平移、时差加法更新。
- 世界坐标 ENU；相机光学系为右、下、前；车体系为前、左、上。
- 结果 `run.enu_origin_lla` 给出 ENU 原点，`run.time_epoch_ns` 为精确保留的纳秒 epoch 字符串。
- 外参尺度字段 **固定 1.0，不参与估计**。单天线 GNSS 姿态不定义，不输出伪造的单位姿态。
- 17 台相机/LiDAR 共 119 个外参及时差参数，GNSS 4 个，共 123 个主参数；轨迹、偏置和路标另计。

## S0—S7 与程序模块

| 步骤 | 实现 |
|---|---|
| S0 | [bag.py](mscalib/io/bag.py)：采集时间、消息与协方差校验；[quality.py](mscalib/preprocess/quality.py)：RTK、采样、激励与留出划分 |
| S1 | [vision.py](mscalib/frontend/vision.py)：KLT、前后向检查、单位球八点 RANSAC；[lidar.py](mscalib/frontend/lidar.py)：体素抽稀与点云前端 |
| S2 | [trajectory.py](mscalib/init/trajectory.py)：静止对准和 GNSS/IMU 初值；[extrinsics.py](mscalib/init/extrinsics.py)：运动拟合/ICP 手眼；[cli.py](mscalib/cli.py)：仅 GNSS/IMU 的运动学预拟合 |
| S3 | [associations.py](mscalib/backend/associations.py)：三角化、多扫描平面图、分离地图点和拟合点 |
| S4 | [factors.py](mscalib/backend/factors.py)：协方差白化、鱼眼像素协方差传播、鲁棒核 |
| S5 | [solver.py](mscalib/backend/solver.py)：分阶段稀疏 LM、路标 Schur 消元、重关联、近似 VCE、边缘协方差 |
| S6 | [checks.py](mscalib/validation/checks.py)：留出预测、两两几何、模拟失锁和残差诊断 |
| S7 | [results.py](mscalib/output/results.py)：YAML/JSON、协方差、质量、轨迹与图表；[word_report.py](mscalib/output/word_report.py)：中文 Word 验证报告 |

`planes` 在阶段配置中表示外循环重建地图，不是 LM 内的独立平面参数块。
当前使用连续时间 SO(3)×R³ 三次 B 样条及一组常值 IMU 偏置。
不将同一 IMU 数据的预积分与原始 IMU 因子重复计权。

## 输出文件

| 文件 | 内容 |
|---|---|
| `calibration.yaml/json` | 17 台设备外参、时差、7×7 局部协方差；GNSS 4×4 协方差；弱方向和候选状态 |
| `validation.json` | GNSS 留出、相机留出重投影、Camera–LiDAR、LiDAR–LiDAR、LiDAR–IMU、Camera–Camera 和失锁诊断 |
| `data_quality.json`、`initialization.json` | 数据质量、初值来源、先验回退、运动学预拟合 |
| `solver_diagnostics.json` | 每次 LM 接受/拒绝、目标、耗时、近似 VCE |
| `trajectory.npz`、`external_covariance.npz` | 数值轨迹控制点及主参数协方差 |
| `report.md`、PNG 图表 | 简要报告、路线、留出 GNSS 残差、迭代曲线 |
| `多传感器联合标定_验证报告.docx`、`report_figures/` | 中文详细验证报告及其配图；原生可编辑 Word 公式、变量定义、门限、结果与限制 |
| `run.log`、`progress.json` | 过程日志和当前阶段 |
| `failure.json` | 已诊断的输入/数值失败；此时不会输出成功形状的标定文件 |

`candidate` 不是通过实车验收；`weak` 表示局部标准差超出示例目标。
所有结果 `production_approved=false`。局部协方差 **不包含完整的地图相关误差和模型偏差**。

## Word 验证报告

标定成功后默认自动生成。只需 `python-docx`（已列为运行依赖），不需要安装 Microsoft Word；
目录域可在 Word 中按 F9 更新。已有结果可以独立重生成，不必重跑标定：

```powershell
& .\.venv\Scripts\python.exe -m mscalib.output.word_report `
  --results output\run_003 --overwrite
```

也可使用安装后的 `mscalib-report` 控制台入口。省略 `--overwrite` 时拒绝覆盖已有文档；
`--output PATH.docx` 可指定另存路径。
报告读取标定/验证 JSON，质量、求解过程和轨迹存在时一并呈现；缺少可选数据会明确说明。
配图嵌入文档，并另存到文档同目录的 `report_figures/`。

如果在运行后另行生成了 `truth_evaluation.json` 或 `tests.xml`，需再运行上述命令将它们纳入报告。
真值仅用于求解后的独立评估，不进入标定。完整测试记录可用
`python -m pytest --junitxml=output\run_003\tests.xml` 生成。
报告以本次运行配置的 `validation.targets` 重新判定真值误差，不沿用旧评估文件的判定布尔值。

在参数文件中设置 `output.write_word_report: false` 可关闭自动 Word 输出。
各验证项的 RMSE 门限由 `validation.report_thresholds` 配置，必须为有限正数；超限比例关注线不得超过 1。
这些是示例开发门限，不是生产验收承诺；“无数据/未评估”不视为通过。
Word 报告配图独立于 `output.write_figures`（后者控制原有简要图表）。

## 示例生成和真值评估

```powershell
& .\.venv\Scripts\python.exe tools\make_synthetic_bag.py `
  --out data\another_demo --duration 60 --workers 4

& .\.venv\Scripts\python.exe tools\evaluate_truth.py `
  --calibration output\my_new_run\calibration.json `
  --truth data\synthetic_1min\truth.yaml `
  --output output\my_new_run\truth_evaluation.json
```

默认示例：60 秒，IMU 200 Hz、GNSS 10 Hz、11 台相机与 6 台 LiDAR 5 Hz；
针孔图像 320×200、鱼眼 320×320。`--image-scale 1.0 --sensor-rate 10` 可生成完整分辨率/更高帧率版本。
生成器模拟自然纹理道路、建筑、静态车辆、逐点扫描运动畸变和测量噪声，不使用标定板。
**真值评估脚本不参与标定。**
源码压缩包不包含较大的 bag 或虚拟环境；本机示例 bag 已保留，也可以按上述命令重新生成。

## 验证范围和重要限制

- 单次一分钟合成数据不能证明城市/高速实车准确度或重复性。
- 已有测试覆盖坐标、镜头模型、ROS 解码、所有因子主要参数雅可比、Schur 与完整法方程一致性、时间戳量化抽样、错误输入、不覆盖输出、原生 Word 公式、报告门限和自动输出阶段。
- 已知几何的控制实验可恢复相机/鱼眼/LiDAR 外参和时差；这不是图像前端的真实精度保证。
- 一分钟渲染 bag 的相机解仍可能因匹配漂移、有限视差、平面运动等成为 `weak`，不得忽略标志直接使用。
- 严格 Baarda 检验、完整相关误差模型、独立路线复验、双天线、IMU 预积分、在线 EKF/滑窗、NHC、共享跨相机路标和 C++/Ceres 移植未包含在此版。报告中的白化残差不是严格 Baarda w 值。
- 若场景动态目标占主导，需要额外语义/运动分割；现有 KLT/RANSAC/鲁棒核并不保证全部动态目标被清除。

算法详细设计及代码说明见 [docs](docs/) 内的 Word 文档；本次实测结果见 [output](output/)。

### 本次最终交付

- [算法详细设计与代码说明（Word）](docs/多传感器联合标定_算法设计与代码说明.docx)
- [候选标定结果](output/run_003/calibration.yaml)
- [人可读验证报告](output/run_003/report.md)
- [详细验证指标](output/run_003/validation.json)
- [合成真值误差与未达标项](output/run_003/truth_evaluation.json)

23 项测试通过，最终一分钟 ROS1 bag 的完整流程已运行。
6 台 LiDAR 达到该合成实验的示例位姿/时差限值，GNSS 杆臂/时差误差也满足示例目标；
**相机仍为弱解，未达到全部示例门限，不能用于生产。**
