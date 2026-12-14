# Project 2 · 鸢尾花分类可视化

本项目用鸢尾花（Iris）数据集比较逻辑回归和随机森林的分类效果，并通过三维图展示预测概率和分类边界。运行一次即可训练模型并生成 7 张图片。数据集随 scikit-learn 安装，无需单独下载。

## 1. 打开项目

安装 [Python](https://www.python.org/downloads/)（本项目已在 Python 3.13.7 上验证）。如果下载的是 ZIP 压缩包，请先解压。

找到同时包含 `main.py`、`tasks.py` 和 `requirements.txt` 的文件夹，在这里打开终端。Windows 用户可以在该文件夹的地址栏输入 `powershell`，然后按回车。

## 2. 安装依赖并运行

首次运行时，依次执行下面两条命令。第一条安装依赖，第二条运行实验。

```bash
python -m pip install -r requirements.txt
python main.py --completed
```

以后在同一环境中只需执行第二条命令。如果 macOS 或 Linux 提示找不到 `python`，请将两条命令中的 `python` 都换成 `python3`。

## 3. 检查结果

终端中会显示 7 行 `SAVED`，最后一行为 `Unfinished plotting calls: 0`。图片会自动保存到项目下的 `outputs/` 文件夹，程序不会弹出绘图窗口。再次运行会覆盖同名图片。

| 文件名 | 图片内容 |
| --- | --- |
| `logistic_regions.png`、`forest_regions.png` | 对比两个模型如何根据花瓣长度和宽度划分三个品种 |
| `logistic_probabilities.png`、`forest_probabilities.png` | 查看两个模型对各品种给出的预测概率 |
| `boundary_3d.png` | 展示三维空间中两个品种的分类边界 |
| `probability_3d.png` | 用颜色表示样本属于 virginica 的预测概率 |
| `combined_3d.png` | 将概率和分类边界叠加，黄色平面表示预测概率为 50% 的位置 |

**核对准确率**时，查看终端开头的两行 `validation accuracy`。两个模型使用相同的 105 条训练样本和 45 条验证样本，随机种子为 `42`。本次运行结果如下。

| 模型 | 验证集准确率 |
| --- | --- |
| 逻辑回归（`logistic`） | 91.11%（41/45） |
| 随机森林（`forest`） | 95.56%（43/45） |

以上准确率仅对应二维分类实验。三维实验增加了花萼宽度这一特征，使用 versicolor 和 virginica 的全部 100 条样本拟合逻辑回归模型，用于展示分类边界和概率变化。

原始任务说明见 [任务 1](task-sources/Task-1.pdf)、[任务 2](task-sources/Task-2.pdf)、[任务 3](task-sources/Task-3.pdf) 和 [任务 4](task-sources/Task-4.pdf)。
