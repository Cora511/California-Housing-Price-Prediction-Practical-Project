#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
房价预测项目 - 快速启动脚本

这个脚本提供了项目的快速启动和演示功能
包含完整的AutoGluon房价预测流程

作者：数据科学助手
日期：2025-01-10
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from autogluon.tabular import TabularPredictor
import os
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

class QuickHousingPredictor:
    """房价预测快速演示类"""
    
    def __init__(self):
        self.data_dir = "data"
        self.model_dir = "models"
        self.predictor = None
        
        # 确保模型目录存在
        os.makedirs(self.model_dir, exist_ok=True)
    
    def load_data(self):
        """加载数据"""
        print("📊 正在加载数据...")
        
        try:
            # 加载训练和测试数据
            train_path = os.path.join(self.data_dir, "processed", "train_data.csv")
            test_path = os.path.join(self.data_dir, "processed", "test_data.csv")
            
            self.train_data = pd.read_csv(train_path)
            self.test_data = pd.read_csv(test_path)
            
            print(f"✅ 训练数据加载成功: {self.train_data.shape}")
            print(f"✅ 测试数据加载成功: {self.test_data.shape}")
            
            return True
            
        except Exception as e:
            print(f"❌ 数据加载失败: {str(e)}")
            return False
    
    def quick_eda(self):
        """快速数据探索"""
        print("\n🔍 快速数据探索分析...")
        
        # 基本信息
        print(f"\n📋 训练数据基本信息:")
        print(f"数据形状: {self.train_data.shape}")
        print(f"特征列: {list(self.train_data.columns[:-1])}")
        print(f"目标变量: {self.train_data.columns[-1]}")
        
        # 目标变量统计
        target_col = 'target'
        print(f"\n🎯 目标变量 '{target_col}' 统计:")
        print(f"平均值: {self.train_data[target_col].mean():.2f}")
        print(f"标准差: {self.train_data[target_col].std():.2f}")
        print(f"最小值: {self.train_data[target_col].min():.2f}")
        print(f"最大值: {self.train_data[target_col].max():.2f}")
        
        # 检查缺失值
        missing_count = self.train_data.isnull().sum().sum()
        print(f"\n🔍 缺失值检查: {missing_count} 个缺失值")
        
        return True
    
    def train_autogluon_model(self, time_limit=300):
        """使用AutoGluon训练模型"""
        print(f"\n🤖 开始使用AutoGluon训练模型 (时间限制: {time_limit}秒)...")
        
        try:
            # 创建预测器
            self.predictor = TabularPredictor(
                label='target',
                path=self.model_dir,
                problem_type='regression',
                eval_metric='root_mean_squared_error'
            )
            
            # 训练模型
            print("🚀 正在训练模型，请稍候...")
            self.predictor.fit(
                train_data=self.train_data,
                time_limit=time_limit,
                presets='medium_quality',  # 中等质量预设
                verbosity=2
            )
            
            print("✅ 模型训练完成！")
            return True
            
        except Exception as e:
            print(f"❌ 模型训练失败: {str(e)}")
            return False
    
    def evaluate_model(self):
        """评估模型性能"""
        print("\n📈 正在评估模型性能...")
        
        try:
            # 在测试集上预测
            X_test = self.test_data.drop('target', axis=1)
            y_test = self.test_data['target']
            
            predictions = self.predictor.predict(X_test)
            
            # 计算评估指标
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            
            mse = mean_squared_error(y_test, predictions)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, predictions)
            r2 = r2_score(y_test, predictions)
            
            print(f"\n🎯 模型性能评估结果:")
            print(f"均方根误差 (RMSE): {rmse:.4f}")
            print(f"平均绝对误差 (MAE): {mae:.4f}")
            print(f"决定系数 (R²): {r2:.4f}")
            
            # 显示模型排行榜
            print(f"\n🏆 AutoGluon模型排行榜:")
            leaderboard = self.predictor.leaderboard()
            print(leaderboard.head())
            
            return predictions, y_test
            
        except Exception as e:
            print(f"❌ 模型评估失败: {str(e)}")
            return None, None
    
    def plot_results(self, predictions, y_test):
        """绘制结果图表"""
        if predictions is None or y_test is None:
            return
            
        print("\n📊 正在生成结果图表...")
        
        try:
            # 创建图表
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('🏠 AutoGluon房价预测结果分析', fontsize=16, fontweight='bold')
            
            # 1. 预测值 vs 真实值散点图
            axes[0, 0].scatter(y_test, predictions, alpha=0.6, color='blue')
            axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
            axes[0, 0].set_xlabel('真实值')
            axes[0, 0].set_ylabel('预测值')
            axes[0, 0].set_title('预测值 vs 真实值')
            axes[0, 0].grid(True, alpha=0.3)
            
            # 2. 残差图
            residuals = y_test - predictions
            axes[0, 1].scatter(predictions, residuals, alpha=0.6, color='green')
            axes[0, 1].axhline(y=0, color='r', linestyle='--')
            axes[0, 1].set_xlabel('预测值')
            axes[0, 1].set_ylabel('残差')
            axes[0, 1].set_title('残差分布图')
            axes[0, 1].grid(True, alpha=0.3)
            
            # 3. 真实值分布
            axes[1, 0].hist(y_test, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            axes[1, 0].set_xlabel('房价')
            axes[1, 0].set_ylabel('频次')
            axes[1, 0].set_title('真实房价分布')
            axes[1, 0].grid(True, alpha=0.3)
            
            # 4. 预测值分布
            axes[1, 1].hist(predictions, bins=30, alpha=0.7, color='lightcoral', edgecolor='black')
            axes[1, 1].set_xlabel('房价')
            axes[1, 1].set_ylabel('频次')
            axes[1, 1].set_title('预测房价分布')
            axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # 保存图表
            plot_path = "房价预测结果分析.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"✅ 结果图表已保存: {plot_path}")
            
            plt.show()
            
        except Exception as e:
            print(f"❌ 图表生成失败: {str(e)}")
    
    def make_sample_predictions(self):
        """进行示例预测"""
        print("\n🔮 进行示例房价预测...")
        
        try:
            # 创建几个示例数据
            sample_data = pd.DataFrame({
                'MedInc': [5.0, 3.0, 8.0],  # 收入中位数
                'HouseAge': [10.0, 30.0, 5.0],  # 房屋年龄
                'AveRooms': [6.0, 5.0, 8.0],  # 平均房间数
                'AveBedrms': [1.2, 1.0, 1.5],  # 平均卧室数
                'Population': [3000.0, 5000.0, 2000.0],  # 人口
                'AveOccup': [3.0, 4.0, 2.5],  # 平均入住率
                'Latitude': [34.0, 36.0, 38.0],  # 纬度
                'Longitude': [-118.0, -120.0, -122.0]  # 经度
            })
            
            predictions = self.predictor.predict(sample_data)
            
            print("\n🏠 示例预测结果:")
            for i, pred in enumerate(predictions):
                print(f"房屋 {i+1}: 预测价格 = {pred:.2f} (十万美元)")
                print(f"  - 收入中位数: {sample_data.iloc[i]['MedInc']:.1f}")
                print(f"  - 房屋年龄: {sample_data.iloc[i]['HouseAge']:.0f}年")
                print(f"  - 平均房间数: {sample_data.iloc[i]['AveRooms']:.1f}")
                print()
            
        except Exception as e:
            print(f"❌ 示例预测失败: {str(e)}")
    
    def run_complete_pipeline(self, time_limit=300):
        """运行完整的预测流程"""
        print("🚀 开始房价预测完整流程...\n")
        print("=" * 60)
        
        # 1. 加载数据
        if not self.load_data():
            return False
        
        # 2. 数据探索
        self.quick_eda()
        
        # 3. 训练模型
        if not self.train_autogluon_model(time_limit):
            return False
        
        # 4. 评估模型
        predictions, y_test = self.evaluate_model()
        
        # 5. 绘制结果
        self.plot_results(predictions, y_test)
        
        # 6. 示例预测
        self.make_sample_predictions()
        
        print("\n" + "=" * 60)
        print("🎉 房价预测项目完成！")
        print("\n📝 项目总结:")
        print("✅ 成功加载加州房价数据集")
        print("✅ 使用AutoGluon自动机器学习")
        print("✅ 完成模型训练和评估")
        print("✅ 生成预测结果分析图表")
        print("✅ 进行示例房价预测")
        
        print("\n💡 学习要点:")
        print("1. AutoGluon自动处理特征工程")
        print("2. 自动选择最佳模型组合")
        print("3. 提供详细的模型性能报告")
        print("4. 支持多种机器学习算法")
        
        return True

def main():
    """主函数"""
    print("🏠 欢迎使用AutoGluon房价预测项目！")
    print("\n这是一个完整的机器学习实战项目，包含:")
    print("📊 数据加载和探索")
    print("🤖 AutoGluon自动机器学习")
    print("📈 模型评估和可视化")
    print("🔮 房价预测演示")
    
    # 创建预测器并运行完整流程
    predictor = QuickHousingPredictor()
    
    # 询问训练时间
    print("\n⏰ 请选择模型训练时间:")
    print("1. 快速模式 (60秒) - 适合快速体验")
    print("2. 标准模式 (300秒) - 推荐选择")
    print("3. 深度模式 (600秒) - 更好性能")
    
    try:
        choice = input("\n请输入选择 (1/2/3，默认2): ").strip()
        if choice == '1':
            time_limit = 60
        elif choice == '3':
            time_limit = 600
        else:
            time_limit = 300
    except:
        time_limit = 300
    
    print(f"\n已选择训练时间: {time_limit}秒")
    
    # 运行完整流程
    success = predictor.run_complete_pipeline(time_limit)
    
    if success:
        print("\n🎊 恭喜！你已经完成了第一个AutoGluon房价预测项目！")
        print("\n📚 接下来可以学习:")
        print("- 特征工程技巧")
        print("- 模型调优方法")
        print("- 更复杂的数据集")
        print("- 模型部署实战")
    else:
        print("\n😞 项目运行遇到问题，请检查环境配置")

if __name__ == "__main__":
    main()