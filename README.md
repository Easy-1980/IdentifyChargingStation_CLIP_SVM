# 基于 CLIP embedding + SVM 的充电桩识别

本项目用于从百度街景图像中筛选充电桩候选图片。当前任务是二分类和排序：

- `keep`: 值得保留，疑似包含充电桩或充电站相关信息
- `filter`: 应过滤，通常是不相关街景、停车设施、栏杆、车辆、树木等干扰

当前主模型是：

```text
CLIP image embedding + LinearSVC
```

也就是先用 CLIP 把图片转成向量特征，再用 LinearSVC 判断 `keep` / `filter`。

## 数据版本

| 版本 | 样本数 | 说明 |
|---|---:|---|
| `v1_403_samples` | 403 | 早期 403 张有效样本 |
| `v2_507_samples` | 507 | 新增 hard negative 后的 507 张有效样本 |

对应 annotation：

```text
data/annotation_403_samples.csv
data/annotation_507_samples.csv
```

原始/归档图片集中放在：

```text
data/images/
```

## 目录说明

```text
configs/
  template/
    experiment_config_template.yaml
```

未来实验配置模板。当前旧脚本不依赖这个 YAML，它只是后续统一配置用。

```text
data/
  annotation_403_samples.csv
  annotation_507_samples.csv
  images/
```

数据与标注。`annotation_*.csv` 记录图片路径、标签、采样点、角度等信息。

```text
embeddings/
  v1_403_samples/
  v2_507_samples/
```

CLIP 特征文件。`clip_embeddings.npz` 是整图特征，`crop_embeddings.npz` 是切图特征，`embedding_metadata.csv` 记录特征和图片的对应关系。

```text
models/
  v1_403_samples/
  v2_507_samples/
```

模型运行记录和配置。当前实验主要保存 grouped CV 的 OOF 结果，没有保存可直接部署的 `.pkl` / `.joblib` 模型文件。

```text
results/
  v1_403_samples/
    full_image/
    crop_image/
  v2_507_samples/
    full_image/
    crop_image/
    full_crop_image_fusion/
```

实验结果。每个实验目录保留核心五类结果：

- `cv_summary.txt`
- PR 曲线
- 混淆矩阵
- threshold / recall 表
- score bins 分析

```text
srcipts/
  SVM/
  webSpider/
```

代码脚本目录。当前目录名按现有结构保留为 `srcipts`。

SVM 相关脚本：

```text
1_extract_clip_embeddings.py
2_full_train_svm_groupcv_mainModel.py
3_crop_experiment.py
4_full_crop_fusion_experiment.py
```

爬取街景图像相关脚本：

```text
webSpider/GetImagesFromWeb.py
```

## 三类实验

### 1. full_image

整图模型。直接使用整张图片的 CLIP embedding 训练 LinearSVC。

这是当前主模型，尤其推荐看：

```text
results/v2_507_samples/full_image/cv_summary.txt
```

### 2. crop_image

切图实验。把一张街景图切成多个局部 crop，提取 crop embedding，再用 crop-MIL 思路判断整张图。

这个实验用于检查“小目标充电桩是否被整图模型漏掉”。

### 3. full_crop_image_fusion

融合实验。把整图分数和 crop 特征组合起来，再训练 fusion LinearSVC。

当前归档结果只保留 fusion 模型本身的结果。

## 重要说明

- 脚本不可直接运行，需调整路径运行。
- 评估结果以 grouped cross validation 的 OOF 结果为准。
- 默认按 `point_name` 分组，避免同一采样点不同角度图片同时出现在训练集和测试集。
- `decision_score` 是 LinearSVC 原始分数。
- sigmoid 转换值只方便排序和观察，不是校准概率。
- 目前结论：`v2_507_samples/full_image` 是最稳定的主结果；`crop_image` 和 `full_crop_image_fusion` 作为对照实验保留。
