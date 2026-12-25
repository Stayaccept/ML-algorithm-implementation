<h1 align="center">用 NumPy 写 9 个经典机器学习算法</h1>

<p align="center">5 个分类实验、1 个聚类实验、3 个降维实验。在 Jupyter Notebook 里对照代码和实验结果。</p>
<p align="center"><a href="KNN.ipynb"><strong>从 KNN 开始</strong></a>　·　<a href="PCA.ipynb">看 PCA 的两张投影图</a>　·　<a href="SVM.ipynb">对照手写 SVM 与 scikit-learn</a></p>

## 同一个点，为什么换了 K 就换了类别？

[KNN.ipynb](KNN.ipynb) 里的 `predict` 先按距离的平方给训练样本排序，再让最近的 K 个邻居投票。假设原点周围只有这三个邻居。

| 邻居 | 到原点的距离 | 类别 |
| --- | ---: | ---: |
| (1, 0) | 1 | 0 |
| (0, 2) | 2 | 1 |
| (3, 0) | 3 | 1 |

只问最近的邻居，答案是 **0**。问三个邻居，**1** 拿到了两票。

<details>
<summary>在 KNN.ipynb 里试一试</summary>

运行导入依赖和定义 `KNN` 类的单元后，新建一个单元，粘贴以下代码。

```python
points = np.array([[1, 0], [0, 2], [3, 0]])
labels = np.array([0, 1, 1])
query = np.array([[0, 0]])

for k in (1, 3):
    model = KNN(K=k, label=2)
    print(k, model.predict(points, labels, query)[0])
```

两行输出分别是 `1 0` 和 `3 1`，左边是 K，右边是预测类别。再把 K 改成 2，看看 `vis.argmax()` 怎么处理平票。

</details>

## 按问题选一本

| 任务 | Notebook | 可以观察什么 |
| --- | --- | --- |
| 分类 | [感知机](Perception.ipynb) | 比较训练前后的两条直线，追踪误分类样本如何改变权重和偏置。 |
| 分类 | [K 近邻](KNN.ipynb) | 在五类二维样本中，邻居的标签如何决定预测结果？ |
| 分类 | [朴素贝叶斯](Naive%20Bayes.ipynb) | 将 8 × 8 的手写数字拆成 64 个像素，用平滑后的条件概率给每个数字打分。 |
| 分类 | [逻辑回归](Logistic%20regression.ipynb) | 从单个样本的预测误差出发，看权重如何更新，最后画出分类边界。 |
| 分类 | [支持向量机（SVM）](SVM.ipynb) | 阅读 RBF 核与 SMO 更新步骤，再看同一划分下的 `sklearn.svm.SVC`。 |
| 聚类 | [K-means](K-means.ipynb) | 看样本如何分配到最近的簇，以及怎样用簇内样本更新中心。 |
| 降维 | [主成分分析（PCA）](PCA.ipynb) | 把手写数字投影到二维，对照手写实现和 scikit-learn 的散点图。 |
| 降维 | [核主成分分析（Kernel PCA）](Kernel%20PCA.ipynb) | 对三维瑞士卷数据使用线性核，观察核矩阵的中心化过程。 |
| 降维 | [线性判别分析（LDA）](LDA.ipynb) | 同样是手写数字，类别标签怎样参与投影方向的计算？ |

## 在本地运行

需要 Python 3 和 Git。以下命令适用于 macOS 或 Linux。示例数据由 scikit-learn 生成，或取自它自带的手写数字数据集，无需另行下载。

```sh
git clone https://github.com/Stayaccept/ML-algorithm-implementation.git
cd ML-algorithm-implementation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab numpy pandas matplotlib scikit-learn
jupyter lab
```

在 JupyterLab 中打开笔记，按顺序运行各个单元。原始笔记使用 Python 3.6.5 或 3.7.3，未锁定依赖版本。部分实验会随机划分训练集或初始化参数，重新运行时的分数和图形可能变化。

感知机的训练循环在整轮没有误分类时才会停止。换用线性不可分的数据前，请先给 `fit` 加上最大迭代次数。

<details>
<summary>原始学习笔记中的公式与实现说明</summary>

- **KNN 和朴素贝叶斯**的开头公式中，`argmin` 应为 `argmax`。代码实际选择票数最多或对数概率最高的类别。KNN 计算的是欧氏距离的平方。
- **SVM** 的手写训练代码直接使用 0 和 1 作为标签，标准二分类 SMO 推导使用 −1 和 +1。解读与 `SVC` 的分数差异时需要考虑这一点。
- **LDA** 中的 `m` 是同类样本向量之和。按类均值计算类间散度时，还要除以该类样本数 `n`。

</details>
