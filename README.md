深度学习框架目标检测算法使用 YOLOv8 进行模型训练排水管道缺陷检测数据集 自动检测并分类管道缺陷 管道缺陷检测数据集的训练及应用。
@[toc]
1市政排水管道缺陷检测数据集

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/26f4ad8c0ae84e75a153ab593f29aad8.png)
### 排水管道缺陷类别表

| 序号 | 类别名 | 名称 |
|------|--------|------|
| 1    | PL     | 破裂 |
| 2    | BX     | 变形 |
| 3    | TL     | 接口材料脱落 |
| 4    | CK     | 错口 |
| 5    | AJ     | 支管暗接 |
| 6    | CR     | 异物穿入 |
| 7    | CJ     | 沉积 |
| 8    | FS     | 腐蚀 |
| 9    | ZW     | 障碍物 |
| 10   | SG     | 树根 |
| 11   | QF     | 起伏 |
| 12   | CQ     | 残墙坝根 |
| 13   | SL     | 渗漏 |
| 14   | JG     | 结垢 |
| 15   | TJ     | 脱节 |
| 16   | YW     | 异物 |
| 17   | Joint  | 管道接口（正常类别） |

---

### 数据集特点总结

- **全面覆盖**：17种排水管道常见缺陷类型，涵盖结构性和功能性缺陷。
- **标准化命名**：每种缺陷都有对应的类别名和中文名称，便于识别和分类。
- **适用性强**：适用于各类排水管道检测与评估任务，支持智能巡检系统、AI辅助诊断等应用。

---

### 典型应用场景

- **智能巡检机器人**：结合图像识别技术，自动检测并分类管道缺陷。
- **健康状态评估**：对管道进行定期检测，评估其健康状况，预防潜在风险。
- **运维管理平台**：集成到市政设施管理系统中，实现数字化、智能化管理。

---


### 一、系统环境搭建

#### 1. 安装 CUDA 驱动
确保机器已经安装了适当版本的 NVIDIA GPU 驱动，并且支持 CUDA。你可以通过运行 `nvidia-smi` 来检查 GPU 的状态和驱动版本。

#### 2. 安装 Anaconda 和创建 Python 虚拟环境
- 下载并安装 [Anaconda](https://www.anaconda.com/products/distribution)。
- 创建虚拟环境：
  ```bash
  conda create -n pipe_defect_detection python=3.9
  conda activate pipe_defect_detection
  ```

#### 3. 安装必要的依赖项
在激活的虚拟环境中安装以下依赖：
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python numpy matplotlib tqdm scikit-learn pandas pillow lxml tensorboard
```

### 二、数据准备


完善 `data.yaml` 文件，并编写完整的训练和推理代码。以下是详细的步骤：

### 一、更新 `data.yaml`

确保 `data.yaml` 文件包含正确的类别名称和路径。

```yaml
# data.yaml
train: ./pipe_dataset/images/train
val: ./pipe_dataset/images/val
test: ./pipe_dataset/images/test

nc: 17  # 类别数量

names:
  - PL  # 破裂
  - BX  # 变形
  - TL  # 接口材料脱落
  - CK  # 错口
  - AJ  # 支管暗接
  - CR  # 异物穿入
  - CJ  # 沉积
  - FS  # 腐蚀
  - ZW  # 障碍物
  - SG  # 树根
  - QF  # 起伏
  - CQ  # 残墙坝根
  - SL  # 渗漏
  - JG  # 结垢
  - TJ  # 脱节
  - YW  # 异物
  - Joint  # 管道接口（正常类别）
```

### 二、VOC 到 YOLO 格式的转换脚本

确保你的数据集中的 XML 文件被正确转换为 YOLO 格式。

```python
import os
from xml.etree.ElementTree import parse
from pathlib import Path

# 定义类别映射
classes = {
    'PL': 0, 'BX': 1, 'TL': 2, 'CK': 3,
    'AJ': 4, 'CR': 5, 'CJ': 6, 'FS': 7,
    'ZW': 8, 'SG': 9, 'QF': 10, 'CQ': 11,
    'SL': 12, 'JG': 13, 'TJ': 14, 'YW': 15,
    'Joint': 16
}

def convert(size, box):
    dw = 1./(size[0])
    dh = 1./(size[1])
    x = (box[0] + box[1])/2.0 - 1
    y = (box[2] + box[3])/2.0 - 1
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x*dw
    w = w*dw
    y = y*dh
    h = h*dh
    return (x,y,w,h)

def convert_annotation(xml_file, output_folder):
    tree = parse(xml_file)
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    for obj in root.iter('object'):
        difficult = obj.find('difficult').text
        cls = obj.find('name').text.strip()
        if cls not in classes or int(difficult) == 1:
            continue
        cls_id = classes[cls]
        xmlbox = obj.find('bndbox')
        b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text),
             float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
        bb = convert((w,h), b)
        with open(os.path.join(output_folder, Path(xml_file).stem + ".txt"), "a") as f:
            f.write(str(cls_id) + " " + " ".join([str(a) for a in bb]) + '\n')

# 执行转换
for xml_file in Path("pipe_dataset/labels_voc").glob('*.xml'):
    convert_annotation(xml_file, "pipe_dataset/labels")
```

### 三、训练模型

使用 YOLOv8 进行模型训练。

```python
from ultralytics import YOLO

# 加载官方预训练模型
model = YOLO('yolov8l.pt')  # 推荐使用 large 模型

# 开始训练
results = model.train(
    data='path/to/data.yaml',
    epochs=200,                 # 工业数据建议 150~300
    batch=16,                   # 根据显存调整（A100 可用 32）
    imgsz=640,                  # 图像尺寸
    optimizer='AdamW',
    lr0=0.001,
    weight_decay=0.0005,
    momentum=0.937,

    # 数据增强
    augment=True,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=5.0,
    translate=0.1,
    scale=0.3,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.1,

    # 正则化
    dropout=0.2,
    label_smoothing=0.05,

    # 学习率调度
    cos_lr=True,

    # 保存
    project='runs/train',
    name='pipe_defect_yolov8l',
    save=True,
    save_period=10,
    exist_ok=False,

    # 缓存
    cache=True
)
```

### 四、推理与评估

#### 1. 单图推理

```python
model = YOLO('runs/train/pipe_defect_yolov8l/weights/best.pt')
results = model('test_image.jpg', conf=0.3)
results[0].show()
```

#### 2. 批量推理

```python
model.predict(
    source='pipe_dataset/images/test',
    save=True,
    project='runs/detect',
    name='pipe_test_results',
    conf=0.3,
    imgsz=640
)
```

#### 3. 模型评估

```python
metrics = model.val(
    data='path/to/data.yaml',
    split='test',
    batch=16,
    imgsz=640,
    save_json=True,
    name='final_eval'
)

print(f"mAP@0.5: {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
```


```

#### 2. VOC 到 YOLO 格式的转换
编写脚本将 VOC 格式的标注文件转换为 YOLO 格式。

```python
import os
from xml.etree.ElementTree import parse
from pathlib import Path

# 定义类别映射
classes = {'crack': 0, 'fracture': 1, ...}  # 根据实际情况填写所有类别

def convert(size, box):
    dw = 1./(size[0])
    dh = 1./(size[1])
    x = (box[0] + box[1])/2.0 - 1
    y = (box[2] + box[3])/2.0 - 1
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x*dw
    w = w*dw
    y = y*dh
    h = h*dh
    return (x,y,w,h)

def convert_annotation(xml_file, output_folder):
    tree = parse(xml_file)
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    for obj in root.iter('object'):
        difficult = obj.find('difficult').text
        cls = obj.find('name').text.lower().strip()
        if cls not in classes or int(difficult) == 1:
            continue
        cls_id = classes[cls]
        xmlbox = obj.find('bndbox')
        b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text),
             float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
        bb = convert((w,h), b)
        with open(os.path.join(output_folder, Path(xml_file).stem + ".txt"), "a") as f:
            f.write(str(cls_id) + " " + " ".join([str(a) for a in bb]) + '\n')

# 执行转换
for xml_file in Path("pipe_dataset/labels_voc").glob('*.xml'):
    convert_annotation(xml_file, "pipe_dataset/labels")
```

#### 3. 数据划分
手动或编写脚本将数据集划分为训练集、验证集和测试集（建议比例为 8:1:1）。

### 三、训练模型

#### 1. 配置 `data.yaml`
根据你的数据集路径和类别定义 `data.yaml` 文件。

#### 2. 训练模型
使用 YOLOv8 开始训练：

```python
from ultralytics import YOLO

model = YOLO('yolov8l.pt')  # 或者 yolov8m.pt/yolov8x.pt 根据需要选择大小
results = model.train(data='path/to/data.yaml', epochs=200, batch=16, imgsz=640)
```

### 四、推理与评估

#### 1. 推理
加载训练好的模型进行图像推理：

```python
model = YOLO('runs/train/exp/weights/best.pt')
results = model('test_image.jpg', conf=0.25)
```

#### 2. 评估
使用验证集或测试集对模型进行评估：

```python
metrics = model.val(data='path/to/data.yaml', split='val')
```

以上文字及代码仅供参考学习使用。
