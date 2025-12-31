# %% [markdown]
# # 模型融合与显著性检测分析（修改版：先标准化再计算综合变量）
# 本代码实现：
# 1. 先对原始变量每一项进行标准化
# 2. 对每个综合变量计算包含的标准化原始变量的平均值
# 3. 多种机器学习模型训练
# 4. 模型融合（Stacking/Blending）
# 5. 预测结果相关性分析
# 6. 融合模型评估
# 7. 显著性检测与统计检验
# 8. 特征重要性分析（原始变量 vs 综合特征）

# %% [markdown]
# ## 1. 导入库与数据准备

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline

# 显著性检测相关库
from scipy import stats
from scipy.stats import ttest_rel, ttest_ind, wilcoxon, friedmanchisquare, f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

# 自定义显示函数
def display_dataframe(df, title=""):
    """统一的DataFrame显示函数"""
    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")
    if hasattr(df, 'to_string'):
        print(df.to_string())
    else:
        print(df)
    print(f"{'='*60}\n")

# %% [markdown]
# ## 2. 数据预处理函数（先标准化再计算综合变量）

# %%
def preprocess_data(df):
    """
    数据预处理函数（修改版）
    步骤：
    1. 对每个原始变量单独进行标准化
    2. 计算每个综合变量：对包含的标准化原始变量取平均值
    
    返回：
    - features_clean: 综合特征（6个维度）
    - target_clean: 目标变量
    - original_features_standardized: 标准化后的原始变量
    - original_features_names: 原始变量名称
    """
    print("开始数据预处理...")
    
    # 保存原始数据用于特征重要性分析
    original_features_df = pd.DataFrame()
    
    # 第一步：收集所有原始变量并单独标准化
    print("步骤1: 收集原始变量并单独标准化...")
    
    # 维度1：物质资源投入（原变量）
    if 'b11' in df.columns:
        original_features_df['b11'] = df['b11'].astype(float)
    if 'b12' in df.columns:
        original_features_df['b12'] = df['b12'].astype(float)
    if 'b13' in df.columns:
        original_features_df['b13'] = df['b13'].astype(float)
    
    # 维度2：课外教育投入（原变量）
    b19_columns = [col for col in df.columns if col.startswith('b19') and col != 'b1900']
    b20_columns = [col for col in df.columns if col.startswith('b20') and col != 'b2000']
    
    for col in b19_columns:
        original_features_df[col] = df[col].astype(float)
    for col in b20_columns:
        original_features_df[col] = df[col].astype(float)
    
    # 维度3：时间投入与督促（原变量）
    mom_supervision_cols = [f'b24a{i}' for i in range(1, 6) if f'b24a{i}' in df.columns]
    dad_supervision_cols = [f'b24b{i}' for i in range(1, 6) if f'b24b{i}' in df.columns]
    
    for col in mom_supervision_cols:
        original_features_df[col] = df[col].astype(float)
    for col in dad_supervision_cols:
        original_features_df[col] = df[col].astype(float)
    
    # 维度4：家庭互动与支持（原变量）
    if 'b2501' in df.columns:
        original_features_df['b2501'] = df['b2501'].astype(float)
    if 'b2502' in df.columns:
        original_features_df['b2502'] = df['b2502'].astype(float)
    
    family_activity_cols = [f'b28{i:02d}' for i in range(1, 7) if f'b28{i:02d}' in df.columns]
    for col in family_activity_cols:
        original_features_df[col] = df[col].astype(float)
    
    # 维度5：教育期望与规划（原变量）
    if 'b31' in df.columns:
        original_features_df['b31'] = df['b31'].astype(float)
    if 'b35' in df.columns:
        original_features_df['b35'] = df['b35'].astype(float)
    
    # 维度6：经济条件（原变量）
    economy_col = 'b09' if 'b09' in df.columns else ('b9' if 'b9' in df.columns else None)
    if economy_col:
        original_features_df[economy_col] = df[economy_col].astype(float)
    
    # 处理NaN值（用0填充，避免标准化时出错）
    original_features_df = original_features_df.fillna(0)
    
    # 对每个原始变量单独进行标准化
    print("步骤2: 对每个原始变量进行标准化...")
    scaler = StandardScaler()
    original_features_standardized = pd.DataFrame(
        scaler.fit_transform(original_features_df),
        columns=original_features_df.columns,
        index=original_features_df.index
    )
    
    # 第二步：计算综合变量（对标准化后的原始变量取平均值）
    print("步骤3: 计算综合变量（标准化后取平均值）...")
    
    # 初始化综合特征DataFrame
    features = pd.DataFrame(index=df.index)
    
    # 综合变量1：物质资源投入
    material_vars = ['b11', 'b12', 'b13']
    existing_material_vars = [var for var in material_vars if var in original_features_standardized.columns]
    if existing_material_vars:
        features['material'] = original_features_standardized[existing_material_vars].mean(axis=1)
        print(f"  物质资源投入: 使用变量 {existing_material_vars}")
    else:
        features['material'] = 0
        print(f"  物质资源投入: 无可用变量")
    
    # 综合变量2：课外教育投入
    extracurricular_vars = b19_columns + b20_columns
    existing_extracurricular_vars = [var for var in extracurricular_vars if var in original_features_standardized.columns]
    if existing_extracurricular_vars:
        features['extracurricular'] = original_features_standardized[existing_extracurricular_vars].mean(axis=1)
        print(f"  课外教育投入: 使用变量 {len(existing_extracurricular_vars)} 个")
    else:
        features['extracurricular'] = 0
        print(f"  课外教育投入: 无可用变量")
    
    # 综合变量3：时间投入与督促
    time_vars = mom_supervision_cols + dad_supervision_cols
    existing_time_vars = [var for var in time_vars if var in original_features_standardized.columns]
    if existing_time_vars:
        features['time'] = original_features_standardized[existing_time_vars].mean(axis=1)
        print(f"  时间投入: 使用变量 {len(existing_time_vars)} 个")
    else:
        features['time'] = 0
        print(f"  时间投入: 无可用变量")
    
    # 综合变量4：家庭互动与支持
    family_vars = ['b2501', 'b2502'] + family_activity_cols
    existing_family_vars = [var for var in family_vars if var in original_features_standardized.columns]
    if existing_family_vars:
        features['family'] = original_features_standardized[existing_family_vars].mean(axis=1)
        print(f"  家庭互动: 使用变量 {len(existing_family_vars)} 个")
    else:
        features['family'] = 0
        print(f"  家庭互动: 无可用变量")
    
    # 综合变量5：教育期望与规划
    expectation_vars = ['b31', 'b35']
    existing_expectation_vars = [var for var in expectation_vars if var in original_features_standardized.columns]
    if existing_expectation_vars:
        features['expectation'] = original_features_standardized[existing_expectation_vars].mean(axis=1)
        print(f"  教育期望: 使用变量 {existing_expectation_vars}")
    else:
        features['expectation'] = 0
        print(f"  教育期望: 无可用变量")
    
    # 综合变量6：经济条件
    economy_vars = [economy_col] if economy_col else []
    existing_economy_vars = [var for var in economy_vars if var in original_features_standardized.columns]
    if existing_economy_vars:
        features['economy'] = original_features_standardized[existing_economy_vars].mean(axis=1)
        print(f"  经济条件: 使用变量 {existing_economy_vars}")
    else:
        features['economy'] = 0
        print(f"  经济条件: 无可用变量")
    
    # 应用权重（可选）
    weights = {
        'material': 0.2,
        'extracurricular': 0.2,
        'time': 0.2,
        'family': 0.2,
        'expectation': 0.15,
        'economy': 0.05
    }
    
    print("步骤4: 应用权重...")
    for col in features.columns:
        if col in weights:
            features[col] = features[col] * weights[col]
            print(f"  {col}: 乘以权重 {weights[col]}")
    
    # 目标变量处理
    if 'c12' in df.columns:
        df['target'] = (
            df['c12']
            .round()
            .astype(float)
            .clip(1, 5)
        )
    else:
        df['target'] = 3.0
    
    # 合并特征和目标
    full_data = pd.concat([features, df['target']], axis=1)
    
    # 删除NaN值
    clean_data = full_data.dropna()
    
    # 分离特征和目标
    features_clean = clean_data.iloc[:, :-1]
    target_clean = clean_data.iloc[:, -1]
    
    # 确保原始变量与综合特征有相同的样本
    original_features_standardized = original_features_standardized.loc[features_clean.index]
    
    print(f"\n数据清洗报告：")
    print(f"原始样本量：{len(df)}")
    print(f"删除包含NaN的样本量：{len(df) - len(clean_data)}")
    print(f"最终有效样本量：{len(clean_data)}")
    print(f"原始变量数量：{original_features_standardized.shape[1]}")
    print(f"综合特征数量：{features_clean.shape[1]}")
    
    if len(target_clean) > 0:
        print("\n目标变量分布：")
        print(target_clean.value_counts(normalize=True).sort_index())
    
    return features_clean, target_clean, original_features_standardized, original_features_df.columns.tolist()

# %% [markdown]
# ## 3. 加载数据并预处理

# %%
# 加载数据
df = pd.read_csv('data_af.tab', sep='\t', low_memory=False)

# 数据预处理
print("数据预处理中...")
features, target, original_features, original_feature_names = preprocess_data(df)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42, stratify=target
)

# 原始变量也进行相同的划分
X_train_original = original_features.loc[X_train.index]
X_test_original = original_features.loc[X_test.index]

print(f"\n训练集大小: {X_train.shape}")
print(f"测试集大小: {X_test.shape}")
print(f"原始变量训练集大小: {X_train_original.shape}")
print(f"原始变量测试集大小: {X_test_original.shape}")

# 显示综合特征的描述性统计
print("\n综合特征描述性统计:")
print(features.describe())

# %% [markdown]
# ## 4. 特征重要性分析：原始变量 vs 综合特征

# %%
def analyze_feature_importance(X_train, X_test, y_train, y_test, feature_names, title):
    """
    使用XGBoost分析特征重要性
    """
    print(f"\n{'='*60}")
    print(f"{title} - 特征重要性分析")
    print(f"{'='*60}")
    
    # 训练XGBoost模型
    xgb_model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42,
        importance_type='weight'  # 使用weight作为重要性类型
    )
    
    xgb_model.fit(X_train, y_train)
    
    # 预测和评估
    y_pred = xgb_model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    
    print(f"模型性能:")
    print(f"  R²: {r2:.4f}")
    print(f"  MSE: {mse:.4f}")
    
    # 获取特征重要性
    importances = xgb_model.feature_importances_
    
    # 创建特征重要性DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    })
    
    # 按重要性排序
    importance_df = importance_df.sort_values('importance', ascending=False)
    
    print(f"\n特征重要性排名:")
    display_dataframe(importance_df.head(10), "前10个最重要的特征")
    
    # 计算累积重要性
    importance_df['cumulative_importance'] = importance_df['importance'].cumsum()
    
    # 找到达到80%和90%重要性的特征数量
    features_80 = (importance_df['cumulative_importance'] <= 0.8).sum()
    features_90 = (importance_df['cumulative_importance'] <= 0.9).sum()
    
    print(f"\n累积重要性分析:")
    print(f"  达到80%重要性所需的特征数量: {features_80}")
    print(f"  达到90%重要性所需的特征数量: {features_90}")
    
    # 可视化特征重要性
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 1. 条形图（前20个特征）
    top_n = min(20, len(importance_df))
    top_features = importance_df.head(top_n)
    
    axes[0].barh(range(top_n), top_features['importance'].values)
    axes[0].set_yticks(range(top_n))
    axes[0].set_yticklabels(top_features['feature'].values)
    axes[0].invert_yaxis()
    axes[0].set_xlabel('特征重要性')
    axes[0].set_title(f'{title} - 前{top_n}个重要特征')
    axes[0].grid(True, alpha=0.3, axis='x')
    
    # 2. 累积重要性图
    axes[1].plot(range(1, len(importance_df)+1), importance_df['cumulative_importance'].values, 
                 marker='o', linewidth=2)
    axes[1].axhline(y=0.8, color='r', linestyle='--', alpha=0.7, label='80%重要性')
    axes[1].axhline(y=0.9, color='g', linestyle='--', alpha=0.7, label='90%重要性')
    axes[1].set_xlabel('特征数量')
    axes[1].set_ylabel('累积重要性')
    axes[1].set_title(f'{title} - 累积重要性曲线')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return importance_df, xgb_model, r2, mse

# 分析原始变量的重要性
print("\n" + "="*80)
print("原始变量特征重要性分析")
print("="*80)

# 由于原始变量可能很多，我们只分析部分变量（前50个以避免内存问题）
if X_train_original.shape[1] > 50:
    print(f"原始变量过多({X_train_original.shape[1]})，仅分析前50个变量")
    X_train_original_reduced = X_train_original.iloc[:, :50]
    X_test_original_reduced = X_test_original.iloc[:, :50]
    original_feature_names_reduced = original_feature_names[:50]
else:
    X_train_original_reduced = X_train_original
    X_test_original_reduced = X_test_original
    original_feature_names_reduced = original_feature_names

original_importance_df, original_xgb_model, original_r2, original_mse = analyze_feature_importance(
    X_train_original_reduced, 
    X_test_original_reduced, 
    y_train, 
    y_test,
    original_feature_names_reduced,
    "原始变量"
)

# 分析综合特征的重要性
print("\n" + "="*80)
print("综合特征重要性分析")
print("="*80)

composite_importance_df, composite_xgb_model, composite_r2, composite_mse = analyze_feature_importance(
    X_train, 
    X_test, 
    y_train, 
    y_test,
    features.columns.tolist(),
    "综合特征"
)

# %% [markdown]
# ## 5. 对比分析：原始变量 vs 综合特征

# %%
def compare_feature_analysis(original_importance_df, composite_importance_df, original_r2, composite_r2):
    """
    对比原始变量和综合特征的分析结果
    """
    print(f"\n{'='*80}")
    print("原始变量 vs 综合特征 - 对比分析")
    print(f"{'='*80}")
    
    # 创建对比表格
    comparison_df = pd.DataFrame({
        '指标': ['特征数量', 'R²分数', 'MSE', '最重要的特征', 'Top3特征累积重要性'],
        '原始变量': [
            len(original_importance_df),
            f"{original_r2:.4f}",
            f"{original_mse:.4f}",
            original_importance_df.iloc[0]['feature'],
            f"{original_importance_df.head(3)['importance'].sum():.2%}"
        ],
        '综合特征': [
            len(composite_importance_df),
            f"{composite_r2:.4f}",
            f"{composite_mse:.4f}",
            composite_importance_df.iloc[0]['feature'],
            f"{composite_importance_df.head(3)['importance'].sum():.2%}"
        ],
        '比较': [
            f"{len(original_importance_df)} vs {len(composite_importance_df)}",
            f"{original_r2:.4f} vs {composite_r2:.4f}",
            f"{original_mse:.4f} vs {composite_mse:.4f}",
            "N/A",
            f"{original_importance_df.head(3)['importance'].sum():.2%} vs {composite_importance_df.head(3)['importance'].sum():.2%}"
        ]
    })
    
    display_dataframe(comparison_df, "对比分析结果")
    
    # 性能比较
    print("\n性能比较:")
    if composite_r2 > original_r2:
        improvement = ((composite_r2 - original_r2) / abs(original_r2)) * 100
        print(f"  ✓ 综合特征模型性能更好")
        print(f"    性能提升: {improvement:.2f}%")
    elif composite_r2 < original_r2:
        improvement = ((original_r2 - composite_r2) / abs(composite_r2)) * 100
        print(f"  ✗ 原始变量模型性能更好")
        print(f"    性能差距: {improvement:.2f}%")
    else:
        print(f"  → 两个模型性能相同")
    
    # 特征效率比较
    features_per_r2_original = len(original_importance_df) / max(original_r2, 0.001)
    features_per_r2_composite = len(composite_importance_df) / max(composite_r2, 0.001)
    
    print(f"\n特征效率比较（特征数量/R²）:")
    print(f"  原始变量: {features_per_r2_original:.1f} 特征/单位R²")
    print(f"  综合特征: {features_per_r2_composite:.1f} 特征/单位R²")
    
    if features_per_r2_composite < features_per_r2_original:
        print(f"  ✓ 综合特征更高效（每个特征贡献更大）")
    else:
        print(f"  ✗ 原始变量更高效")
    
    # 可视化对比
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. 模型性能对比
    models = ['原始变量', '综合特征']
    r2_scores = [original_r2, composite_r2]
    
    bars = axes[0, 0].bar(models, r2_scores, color=['skyblue', 'lightcoral'])
    axes[0, 0].set_ylabel('R²分数')
    axes[0, 0].set_title('模型性能对比 (R²)')
    axes[0, 0].set_ylim([0, max(r2_scores) * 1.2])
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for i, (bar, score) in enumerate(zip(bars, r2_scores)):
        axes[0, 0].text(i, bar.get_height() + 0.01, f'{score:.4f}', ha='center', va='bottom')
    
    # 2. 特征数量对比
    feature_counts = [len(original_importance_df), len(composite_importance_df)]
    bars = axes[0, 1].bar(models, feature_counts, color=['lightblue', 'lightpink'])
    axes[0, 1].set_ylabel('特征数量')
    axes[0, 1].set_title('特征数量对比')
    axes[0, 1].set_ylim([0, max(feature_counts) * 1.2])
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for i, (bar, count) in enumerate(zip(bars, feature_counts)):
        axes[0, 1].text(i, bar.get_height() + max(feature_counts)*0.01, f'{count}', ha='center', va='bottom')
    
    # 3. 特征重要性分布对比
    axes[1, 0].boxplot([original_importance_df['importance'].values, 
                    composite_importance_df['importance'].values],
                   labels=models)
    axes[1, 0].set_ylabel('特征重要性')
    axes[1, 0].set_title('特征重要性分布对比')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 特征效率对比
    efficiency_values = [features_per_r2_original, features_per_r2_composite]
    bars = axes[1, 1].bar(models, efficiency_values, color=['lightgreen', 'lightyellow'])
    axes[1, 1].set_ylabel('特征/单位R²')
    axes[1, 1].set_title('特征效率对比（越低越好）')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for i, (bar, value) in enumerate(zip(bars, efficiency_values)):
        axes[1, 1].text(i, bar.get_height() + 0.1, f'{value:.1f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    # 保存对比结果
    comparison_summary = {
        '比较维度': ['原始变量', '综合特征'],
        '特征数量': [len(original_importance_df), len(composite_importance_df)],
        'R²分数': [original_r2, composite_r2],
        'MSE': [original_mse, composite_mse],
        '最重要的特征': [original_importance_df.iloc[0]['feature'], composite_importance_df.iloc[0]['feature']],
        'Top1特征重要性': [original_importance_df.iloc[0]['importance'], composite_importance_df.iloc[0]['importance']],
        '特征效率(特征数/R²)': [features_per_r2_original, features_per_r2_composite]
    }
    
    comparison_summary_df = pd.DataFrame(comparison_summary)
    return comparison_summary_df

# 执行对比分析
comparison_summary = compare_feature_analysis(
    original_importance_df, 
    composite_importance_df, 
    original_r2, 
    composite_r2
)

# %% [markdown]
# ## 6. 详细分析综合特征的构成

# %%
def analyze_composite_construction(features, original_features_standardized):
    """
    分析综合特征的构成：显示每个综合特征包含哪些原始变量
    """
    print(f"\n{'='*80}")
    print("综合特征构成分析")
    print(f"{'='*80}")
    
    # 定义综合特征与原始变量的映射关系（根据preprocess_data函数中的定义）
    composite_components = {
        'material': ['b11', 'b12', 'b13'],
        'extracurricular': [col for col in original_features_standardized.columns 
                          if col.startswith('b19') or col.startswith('b20')],
        'time': [col for col in original_features_standardized.columns 
                if col.startswith('b24a') or col.startswith('b24b')],
        'family': [col for col in original_features_standardized.columns 
                  if col.startswith('b250') or col.startswith('b28')],
        'expectation': ['b31', 'b35'],
        'economy': ['b09', 'b9']
    }
    
    # 清理映射关系，只保留实际存在的变量
    for composite, vars_list in composite_components.items():
        existing_vars = [var for var in vars_list if var in original_features_standardized.columns]
        composite_components[composite] = existing_vars
    
    # 创建构成分析表格
    construction_analysis = []
    
    for composite_feature in features.columns:
        if composite_feature in composite_components:
            component_vars = composite_components[composite_feature]
            num_vars = len(component_vars)
            
            # 计算综合特征与各成分的相关性
            if num_vars > 0:
                correlations = []
                for var in component_vars:
                    corr = np.corrcoef(features[composite_feature], original_features_standardized[var])[0, 1]
                    correlations.append(abs(corr))
                
                avg_correlation = np.mean(correlations) if correlations else 0
                max_correlation = np.max(correlations) if correlations else 0
                min_correlation = np.min(correlations) if correlations else 0
                
                # 显示前5个成分（如果有很多）
                if num_vars > 5:
                    top_components = component_vars[:5]
                    components_str = ', '.join(top_components) + f" ... 等{num_vars}个变量"
                else:
                    components_str = ', '.join(component_vars)
            else:
                avg_correlation = 0
                max_correlation = 0
                min_correlation = 0
                components_str = "无"
            
            construction_analysis.append({
                '综合特征': composite_feature,
                '包含变量数量': num_vars,
                '主要成分': components_str,
                '平均相关性': f"{avg_correlation:.3f}",
                '最大相关性': f"{max_correlation:.3f}",
                '最小相关性': f"{min_correlation:.3f}"
            })
    
    # 创建分析结果DataFrame
    construction_df = pd.DataFrame(construction_analysis)
    
    if not construction_df.empty:
        print(f"\n综合特征构成分析结果:")
        display_dataframe(construction_df, "综合特征构成详情")
        
        # 可视化分析结果
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. 每个综合特征包含的变量数量
        composite_names = construction_df['综合特征']
        var_counts = construction_df['包含变量数量']
        
        axes[0, 0].bar(composite_names, var_counts, color='skyblue')
        axes[0, 0].set_xlabel('综合特征')
        axes[0, 0].set_ylabel('包含变量数量')
        axes[0, 0].set_title('每个综合特征包含的原始变量数量')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for i, count in enumerate(var_counts):
            axes[0, 0].text(i, count + 0.1, str(count), ha='center', va='bottom')
        
        # 2. 平均相关性
        avg_correlations = construction_df['平均相关性'].astype(float)
        
        axes[0, 1].bar(composite_names, avg_correlations, color='lightgreen')
        axes[0, 1].set_xlabel('综合特征')
        axes[0, 1].set_ylabel('平均相关性')
        axes[0, 1].set_title('综合特征与成分的平均相关性')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='中等相关性')
        axes[0, 1].axhline(y=0.7, color='g', linestyle='--', alpha=0.5, label='强相关性')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # 3. 特征值分布（箱线图）
        correlation_data = []
        labels = []
        
        for _, row in construction_df.iterrows():
            composite = row['综合特征']
            if composite in composite_components:
                component_vars = composite_components[composite]
                if component_vars:
                    corrs = []
                    for var in component_vars:
                        corr = np.corrcoef(features[composite], original_features_standardized[var])[0, 1]
                        corrs.append(corr)
                    correlation_data.append(corrs)
                    labels.append(composite)
        
        if correlation_data:
            axes[1, 0].boxplot(correlation_data, labels=labels)
            axes[1, 0].set_xlabel('综合特征')
            axes[1, 0].set_ylabel('相关性')
            axes[1, 0].set_title('综合特征与成分的相关性分布')
            axes[1, 0].tick_params(axis='x', rotation=45)
            axes[1, 0].axhline(y=0, color='gray', linestyle='-', alpha=0.3)
            axes[1, 0].grid(True, alpha=0.3)
        
        # 4. 特征构成热图（简化版）
        # 创建相关性矩阵
        if len(construction_df) > 0:
            # 选择前3个综合特征进行分析
            top_composites = construction_df.head(3)['综合特征'].tolist()
            
            # 收集这些综合特征的所有成分
            all_components = []
            for composite in top_composites:
                if composite in composite_components:
                    all_components.extend(composite_components[composite][:5])  # 每个综合特征取前5个成分
            
            # 去重
            all_components = list(set(all_components))
            
            if all_components:
                # 创建相关性矩阵
                corr_matrix = np.zeros((len(top_composites), len(all_components)))
                
                for i, composite in enumerate(top_composites):
                    for j, component in enumerate(all_components):
                        if component in original_features_standardized.columns:
                            corr = np.corrcoef(features[composite], original_features_standardized[component])[0, 1]
                            corr_matrix[i, j] = corr
                
                # 绘制热图
                im = axes[1, 1].imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
                axes[1, 1].set_xticks(range(len(all_components)))
                axes[1, 1].set_xticklabels(all_components, rotation=90, fontsize=8)
                axes[1, 1].set_yticks(range(len(top_composites)))
                axes[1, 1].set_yticklabels(top_composites)
                axes[1, 1].set_title('综合特征与主要成分的相关性热图')
                plt.colorbar(im, ax=axes[1, 1])
        
        plt.tight_layout()
        plt.show()
    
    return construction_df, composite_components

# 执行综合特征构成分析
construction_df, composite_components = analyze_composite_construction(features, original_features)

# %% [markdown]
# ## 7. 保存分析结果

# %%
# 保存特征重要性分析结果
print("\n" + "="*80)
print("保存分析结果")
print("="*80)

# 保存原始变量重要性
original_importance_df.to_csv('original_features_importance_new.csv', index=False, encoding='utf-8-sig')
print(f"✅ 原始变量重要性已保存到: original_features_importance_new.csv")

# 保存综合特征重要性
composite_importance_df.to_csv('composite_features_importance_new.csv', index=False, encoding='utf-8-sig')
print(f"✅ 综合特征重要性已保存到: composite_features_importance_new.csv")

# 保存对比分析结果
comparison_summary.to_csv('feature_comparison_summary_new.csv', index=False, encoding='utf-8-sig')
print(f"✅ 对比分析结果已保存到: feature_comparison_summary_new.csv")

# 保存综合特征构成分析结果
if 'construction_df' in locals() and not construction_df.empty:
    construction_df.to_csv('composite_construction_analysis.csv', index=False, encoding='utf-8-sig')
    print(f"✅ 综合特征构成分析已保存到: composite_construction_analysis.csv")

# 保存综合特征描述性统计
features.describe().to_csv('composite_features_descriptive_stats.csv', encoding='utf-8-sig')
print(f"✅ 综合特征描述性统计已保存到: composite_features_descriptive_stats.csv")

# 创建综合报告
summary_report = f"""
特征重要性分析报告（先标准化再计算综合变量）
{'='*80}

一、基本情况
原始变量数量: {len(original_importance_df)}
综合特征数量: {len(composite_importance_df)}
特征维度减少: {(1 - len(composite_importance_df)/len(original_importance_df))*100:.1f}%

二、模型性能比较
原始变量模型 R²: {original_r2:.4f}
综合特征模型 R²: {composite_r2:.4f}
性能差异: {(composite_r2 - original_r2):.4f} ({(composite_r2/original_r2 - 1)*100 if original_r2 != 0 else 0:.1f}%)

三、特征重要性对比
原始变量最重要的特征: {original_importance_df.iloc[0]['feature']} (重要性: {original_importance_df.iloc[0]['importance']:.4f})
综合特征最重要的特征: {composite_importance_df.iloc[0]['feature']} (重要性: {composite_importance_df.iloc[0]['importance']:.4f})

四、综合特征构建方法
构建步骤:
1. 对每个原始变量进行单独标准化
2. 将相关原始变量分组（6个维度）
3. 对每组标准化后的原始变量取平均值
4. 应用权重分配

五、主要发现
1. 特征效率: 综合特征使用 {len(composite_importance_df)} 个特征达到了原始变量 {len(original_importance_df)} 个特征的 {composite_r2/original_r2*100 if original_r2 != 0 else 0:.1f}% 性能
2. 可解释性: 综合特征更容易解释，每个特征代表明确的家庭资本维度
3. 计算效率: 综合特征大幅减少了特征维度，提高了模型训练和预测速度

六、建议
基于当前分析，建议：{'使用综合特征模型' if composite_r2 > original_r2 * 0.9 else '进一步优化综合特征构建方法'}
"""

# 保存报告
with open('feature_importance_analysis_report_new.txt', 'w', encoding='utf-8') as f:
    f.write(summary_report)

print(f"✅ 分析报告已保存到: feature_importance_analysis_report_new.txt")
print(f"\n🎯 特征重要性分析完成！")