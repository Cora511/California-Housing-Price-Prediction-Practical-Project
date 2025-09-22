#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
房价预测项目 - 数据下载器

这个脚本用于下载和准备房价预测所需的数据集
支持多种数据源：加州房价、波士顿房价等

作者：数据科学助手
日期：2025-01-10
"""

import pandas as pd
import numpy as np
import os
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class HousingDataDownloader:
    """房价数据下载和预处理类"""
    
    def __init__(self, data_dir="../data"):
        self.data_dir = data_dir
        self.raw_dir = os.path.join(data_dir, "raw")
        self.processed_dir = os.path.join(data_dir, "processed")
        
        # 确保目录存在
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
    
    def download_california_housing(self):
        """下载加州房价数据集"""
        print("🏠 正在下载加州房价数据集...")
        
        try:
            # 获取加州房价数据
            housing = fetch_california_housing()
            
            # 创建DataFrame
            df = pd.DataFrame(housing.data, columns=housing.feature_names)
            df['target'] = housing.target
            
            # 保存原始数据
            raw_path = os.path.join(self.raw_dir, "california_housing_raw.csv")
            df.to_csv(raw_path, index=False)
            
            print(f"✅ 原始数据已保存到: {raw_path}")
            print(f"📊 数据形状: {df.shape}")
            print(f"🎯 特征列: {list(df.columns[:-1])}")
            print(f"🏷️ 目标变量: target (房价中位数，单位：十万美元)")
            
            return df
            
        except Exception as e:
            print(f"❌ 下载失败: {str(e)}")
            return None
    
    def create_sample_data(self, n_samples=1000):
        """创建示例房价数据（用于演示）"""
        print(f"🎲 正在创建 {n_samples} 条示例房价数据...")
        
        np.random.seed(42)
        
        # 生成特征数据
        data = {
            'MedInc': np.random.normal(5.0, 2.0, n_samples),  # 收入中位数
            'HouseAge': np.random.uniform(1, 50, n_samples),   # 房屋年龄
            'AveRooms': np.random.normal(6.0, 1.0, n_samples), # 平均房间数
            'AveBedrms': np.random.normal(1.0, 0.2, n_samples), # 平均卧室数
            'Population': np.random.uniform(500, 5000, n_samples), # 人口
            'AveOccup': np.random.normal(3.0, 0.5, n_samples), # 平均入住率
            'Latitude': np.random.uniform(32.5, 42.0, n_samples), # 纬度
            'Longitude': np.random.uniform(-124.3, -114.3, n_samples) # 经度
        }
        
        df = pd.DataFrame(data)
        
        # 生成目标变量（房价）
        # 简单的线性关系 + 噪声
        df['target'] = (df['MedInc'] * 0.5 + 
                       df['AveRooms'] * 0.3 + 
                       (50 - df['HouseAge']) * 0.01 + 
                       np.random.normal(0, 0.5, n_samples))
        
        # 确保房价为正数
        df['target'] = np.maximum(df['target'], 0.1)
        
        # 保存示例数据
        sample_path = os.path.join(self.raw_dir, "sample_housing_data.csv")
        df.to_csv(sample_path, index=False)
        
        print(f"✅ 示例数据已保存到: {sample_path}")
        print(f"📊 数据形状: {df.shape}")
        
        return df
    
    def preprocess_data(self, df, test_size=0.2):
        """数据预处理和分割"""
        print("🔧 正在进行数据预处理...")
        
        # 检查缺失值
        missing_info = df.isnull().sum()
        if missing_info.sum() > 0:
            print(f"⚠️ 发现缺失值:\n{missing_info[missing_info > 0]}")
            # 简单填充缺失值
            df = df.fillna(df.mean())
        
        # 分离特征和目标
        X = df.drop('target', axis=1)
        y = df['target']
        
        # 训练测试分割
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # 保存处理后的数据
        train_data = pd.concat([X_train, y_train], axis=1)
        test_data = pd.concat([X_test, y_test], axis=1)
        
        train_path = os.path.join(self.processed_dir, "train_data.csv")
        test_path = os.path.join(self.processed_dir, "test_data.csv")
        
        train_data.to_csv(train_path, index=False)
        test_data.to_csv(test_path, index=False)
        
        print(f"✅ 训练数据已保存到: {train_path} (形状: {train_data.shape})")
        print(f"✅ 测试数据已保存到: {test_path} (形状: {test_data.shape})")
        
        return X_train, X_test, y_train, y_test
    
    def get_data_info(self, df):
        """显示数据基本信息"""
        print("\n📋 数据基本信息:")
        print(f"数据形状: {df.shape}")
        print(f"\n📊 数据类型:\n{df.dtypes}")
        print(f"\n📈 数值统计:\n{df.describe()}")
        
        # 检查目标变量分布
        if 'target' in df.columns:
            print(f"\n🎯 目标变量统计:")
            print(f"最小值: {df['target'].min():.2f}")
            print(f"最大值: {df['target'].max():.2f}")
            print(f"平均值: {df['target'].mean():.2f}")
            print(f"中位数: {df['target'].median():.2f}")

def main():
    """主函数 - 演示数据下载流程"""
    print("🚀 开始房价预测数据准备流程...\n")
    
    # 创建下载器
    downloader = HousingDataDownloader()
    
    # 尝试下载真实数据
    df = downloader.download_california_housing()
    
    if df is None:
        print("\n⚠️ 真实数据下载失败，使用示例数据...")
        df = downloader.create_sample_data()
    
    # 显示数据信息
    downloader.get_data_info(df)
    
    # 数据预处理
    X_train, X_test, y_train, y_test = downloader.preprocess_data(df)
    
    print("\n🎉 数据准备完成！")
    print("\n📝 下一步操作:")
    print("1. 打开 Jupyter Lab: http://127.0.0.1:8888")
    print("2. 运行 notebooks/01_房价预测_数据探索.ipynb")
    print("3. 运行 notebooks/02_AutoGluon建模实战.ipynb")
    print("\n💡 提示: 所有数据文件已保存在 data/ 目录下")

if __name__ == "__main__":
    main()