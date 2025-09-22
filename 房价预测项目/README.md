# 🏠 AutoGluon房价预测实战项目

## 🎯 项目简介

这是一个完整的机器学习实战项目，使用AutoGluon自动机器学习框架进行房价预测。项目包含从数据获取、探索分析、模型训练到结果可视化的完整流程，特别适合数据科学初学者学习。

## 🚀 快速开始

### 方式一：一键运行（推荐新手）

```bash
# 在项目根目录运行
python quick_start.py
```

这个脚本会自动完成：
- 📊 数据加载和探索
- 🤖 AutoGluon模型训练
- 📈 性能评估和可视化
- 🔮 示例预测演示

### 方式二：Jupyter Lab交互式学习

1. **启动Jupyter Lab**
   ```bash
   jupyter lab --no-browser --port=8888
   ```
   
2. **打开浏览器访问**
   ```
   http://127.0.0.1:8888/lab?token=你的token
   ```

3. **按顺序运行笔记本**
   - `notebooks/01_房价预测_数据探索.ipynb` - 数据探索和可视化
   - `notebooks/02_AutoGluon建模实战.ipynb` - AutoGluon建模实战

## 📁 项目结构

```
房价预测项目/
├── 📄 README.md                    # 项目说明文档
├── 📄 requirements.txt             # 依赖包列表
├── 📄 quick_start.py              # 一键运行脚本
├── 📄 项目方案.md                  # 详细项目方案
├── 📂 data/                       # 数据目录
│   ├── 📂 raw/                    # 原始数据
│   │   └── california_housing_raw.csv
│   └── 📂 processed/              # 处理后数据
│       ├── train_data.csv
│       └── test_data.csv
├── 📂 notebooks/                  # Jupyter笔记本
│   ├── 01_房价预测_数据探索.ipynb
│   └── 02_AutoGluon建模实战.ipynb
├── 📂 src/                        # 源代码
│   └── data_downloader.py         # 数据下载脚本
└── 📂 models/                     # 模型保存目录
```

## 🎓 学习目标

通过这个项目，你将学会：

### 🔰 初级技能
- ✅ 使用pandas进行数据处理
- ✅ 使用matplotlib/seaborn进行数据可视化
- ✅ 理解机器学习的基本流程
- ✅ 掌握AutoGluon的基本使用

### 🔥 进阶技能
- ✅ 自动特征工程技术
- ✅ 模型集成和优化
- ✅ 超参数自动调优
- ✅ 模型性能评估和解释

### 🚀 高级技能
- ✅ 生产环境模型部署
- ✅ 模型监控和维护
- ✅ A/B测试和模型更新
- ✅ 大规模数据处理

## 📊 数据集介绍

### 加州房价数据集
- **数据来源**: sklearn.datasets
- **样本数量**: 20,640条记录
- **特征数量**: 8个特征
- **目标变量**: 房价中位数（单位：十万美元）

### 特征说明
| 特征名 | 中文名 | 描述 |
|--------|--------|------|
| MedInc | 收入中位数 | 街区收入中位数 |
| HouseAge | 房屋年龄 | 房屋平均年龄 |
| AveRooms | 平均房间数 | 每户平均房间数 |
| AveBedrms | 平均卧室数 | 每户平均卧室数 |
| Population | 人口数 | 街区人口数 |
| AveOccup | 平均入住率 | 每户平均入住人数 |
| Latitude | 纬度 | 地理纬度 |
| Longitude | 经度 | 地理经度 |

## 🤖 AutoGluon简介

AutoGluon是亚马逊开发的自动机器学习框架，具有以下优势：

### ✨ 核心特性
- 🎯 **自动化程度高**: 自动特征工程、模型选择、超参数优化
- 🏆 **性能优秀**: 在多个基准测试中表现出色
- 🚀 **使用简单**: 几行代码即可训练高质量模型
- 🔧 **高度可定制**: 支持自定义模型和预处理

### 🛠️ 支持的算法
- 🌳 **树模型**: LightGBM, XGBoost, CatBoost, Random Forest
- 🧠 **神经网络**: TabNet, MLP, FastAI
- 📈 **线性模型**: Linear Regression, Ridge, Lasso
- 🎭 **集成方法**: Stacking, Bagging, Blending

## 📈 项目运行流程

### 第一步：环境准备
```bash
# 安装依赖
pip install -r requirements.txt

# 下载数据
python src/data_downloader.py
```

### 第二步：数据探索
- 📊 数据基本信息统计
- 🔍 缺失值和异常值检查
- 📈 特征分布可视化
- 🔗 特征相关性分析

### 第三步：模型训练
```python
from autogluon.tabular import TabularPredictor

# 创建预测器
predictor = TabularPredictor(label='target')

# 训练模型
predictor.fit(train_data, time_limit=300)
```

### 第四步：模型评估
- 📊 性能指标计算（RMSE, MAE, R²）
- 📈 预测结果可视化
- 🏆 模型排行榜分析
- 🔍 特征重要性解释

### 第五步：预测应用
- 🔮 新数据预测
- 💡 结果解释和分析
- 📋 预测报告生成

## 🎯 性能指标说明

### 📊 评估指标
- **RMSE (均方根误差)**: 预测误差的标准差，越小越好
- **MAE (平均绝对误差)**: 预测误差的平均值，越小越好
- **R² (决定系数)**: 模型解释方差的比例，越接近1越好

### 🎯 性能基准
- 🥇 **优秀**: R² > 0.8, RMSE < 0.5
- 🥈 **良好**: R² > 0.6, RMSE < 0.8
- 🥉 **一般**: R² > 0.4, RMSE < 1.2

## 🔧 常见问题解决

### Q1: AutoGluon安装失败
```bash
# 尝试使用conda安装
conda install -c conda-forge autogluon

# 或者升级pip后重试
pip install --upgrade pip
pip install autogluon
```

### Q2: 内存不足
```python
# 减少训练时间或使用更少数据
predictor.fit(train_data, time_limit=60, sample_size=1000)
```

### Q3: Jupyter Lab无法启动
```bash
# 检查端口是否被占用
netstat -ano | findstr :8888

# 使用不同端口
jupyter lab --port=8889
```

## 📚 扩展学习

### 🎯 进阶项目
1. **图像分类项目** - 使用AutoGluon Vision
2. **文本分析项目** - 使用AutoGluon Text
3. **时间序列预测** - 使用AutoGluon Forecasting
4. **推荐系统** - 协同过滤算法

### 📖 学习资源
- 📘 [AutoGluon官方文档](https://auto.gluon.ai/)
- 📙 [机器学习实战教程](https://github.com/ageron/handson-ml2)
- 📗 [数据科学竞赛平台](https://www.kaggle.com/)
- 📕 [Python数据分析库](https://pandas.pydata.org/)

## 🎉 项目完成检查清单

- [ ] ✅ 成功安装所有依赖包
- [ ] ✅ 成功下载和加载数据
- [ ] ✅ 完成数据探索分析
- [ ] ✅ 成功训练AutoGluon模型
- [ ] ✅ 完成模型性能评估
- [ ] ✅ 生成预测结果图表
- [ ] ✅ 理解AutoGluon工作原理
- [ ] ✅ 能够进行新数据预测

## 🤝 贡献和反馈

如果你在学习过程中遇到问题或有改进建议，欢迎：
- 🐛 报告Bug和问题
- 💡 提出功能建议
- 📝 完善文档内容
- 🎯 分享学习心得

## 📄 许可证

本项目采用MIT许可证，详见LICENSE文件。

---

**🎊 恭喜你开始数据科学之旅！记住：实践是最好的老师，不断动手练习才能真正掌握机器学习技能！**

**💪 加油，未来的数据科学家！**