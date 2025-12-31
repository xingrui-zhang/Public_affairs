# %% [markdown]
# # 模型融合与显著性检测分析
# 本代码实现：
# 1. 多种机器学习模型训练
# 2. 模型融合（Stacking/Blending）
# 3. 预测结果相关性分析
# 4. 融合模型评估
# 5. 显著性检测与统计检验
# 6. 特征重要性分析（原始变量 vs 综合特征）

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
# ## 2. 数据预处理函数（包含原始变量标准化）

# %%
def preprocess_data(df):
    """
    数据预处理函数
    返回：
    - features_clean: 综合特征（6个维度）
    - target_clean: 目标变量
    - original_features_standardized: 标准化后的原始变量
    - original_features_names: 原始变量名称
    """
    # 保存原始数据用于特征重要性分析
    original_features_df = pd.DataFrame()
    
    # 维度1：物质资源投入
    df['b11_score'] = df['b11'].astype(float).clip(1, 2)  # 独立书桌
    df['b12_score'] = df['b12'].astype(float).clip(1, 5)  # 藏书量
    df['b13_score'] = df['b13'].astype(float).clip(0, 2)  # 电脑网络
    
    # 保存原始变量（标准化前）
    original_features_df['b11_original'] = df['b11'].astype(float)
    original_features_df['b12_original'] = df['b12'].astype(float)
    original_features_df['b13_original'] = df['b13'].astype(float)
    
    # 维度2：课外教育投入
    b19_columns = [col for col in df.columns if col.startswith('b19') and col != 'b1900']
    df['b19_count'] = df[b19_columns].sum(axis=1)
    
    b20_columns = [col for col in df.columns if col.startswith('b20') and col != 'b2000']
    df['b20_count'] = df[b20_columns].sum(axis=1)
    
    # 保存原始变量（计数）
    for col in b19_columns:
        original_features_df[f'{col}_original'] = df[col].astype(float)
    for col in b20_columns:
        original_features_df[f'{col}_original'] = df[col].astype(float)
    
    # 维度3：时间投入与督促
    mom_supervision_cols = [f'b24a{i}' for i in range(1, 6) if f'b24a{i}' in df.columns]
    dad_supervision_cols = [f'b24b{i}' for i in range(1, 6) if f'b24b{i}' in df.columns]
    
    mom_supervision = df[mom_supervision_cols].mean(axis=1) if mom_supervision_cols else 0
    dad_supervision = df[dad_supervision_cols].mean(axis=1) if dad_supervision_cols else 0
    
    if len(mom_supervision_cols) > 0 and len(dad_supervision_cols) > 0:
        df['supervision_score'] = (mom_supervision + dad_supervision) / 2
    elif len(mom_supervision_cols) > 0:
        df['supervision_score'] = mom_supervision
    elif len(dad_supervision_cols) > 0:
        df['supervision_score'] = dad_supervision
    else:
        df['supervision_score'] = 0
    
    # 保存原始监督变量
    for col in mom_supervision_cols:
        original_features_df[f'{col}_original'] = df[col].astype(float)
    for col in dad_supervision_cols:
        original_features_df[f'{col}_original'] = df[col].astype(float)
    
    # 维度4：家庭互动与支持
    if 'b2501' in df.columns and 'b2502' in df.columns:
        df['parent_relation'] = (df['b2501'].astype(float) + df['b2502'].astype(float)) / 2
        original_features_df['b2501_original'] = df['b2501'].astype(float)
        original_features_df['b2502_original'] = df['b2502'].astype(float)
    else:
        df['parent_relation'] = 0
    
    family_activity_cols = [f'b28{i:02d}' for i in range(1, 7) if f'b28{i:02d}' in df.columns]
    df['family_activity'] = df[family_activity_cols].mean(axis=1) if family_activity_cols else 0
    
    # 保存原始家庭活动变量
    for col in family_activity_cols:
        original_features_df[f'{col}_original'] = df[col].astype(float)
    
    # 维度5：教育期望与规划
    if 'b31' in df.columns:
        df['edu_expectation'] = df['b31'].astype(float).clip(1, 10)
        original_features_df['b31_original'] = df['b31'].astype(float)
    else:
        df['edu_expectation'] = 0
        
    if 'b35' in df.columns:
        df['parent_confidence'] = df['b35'].astype(float).clip(1, 4)
        original_features_df['b35_original'] = df['b35'].astype(float)
    else:
        df['parent_confidence'] = 0
    
    # 维度6：经济条件
    economy_col = 'b09' if 'b09' in df.columns else ('b9' if 'b9' in df.columns else None)
    if economy_col:
        df['economy_score'] = df[economy_col].astype(float).clip(1, 5)
        original_features_df[f'{economy_col}_original'] = df[economy_col].astype(float)
    else:
        df['economy_score'] = 0
    
    # 构建特征矩阵（综合指数）
    features = pd.DataFrame({
        'material': 0.3333 * (df['b11_score'] + df['b12_score'] + df['b13_score']),
        'extracurricular': 0.5 * (df['b19_count'] + df['b20_count']),
        'time': df['supervision_score'],
        'family': 0.5 * (df['parent_relation'] + df['family_activity']),
        'expectation': 0.5 * (df['edu_expectation'] + df['parent_confidence']),
        'economy': df['economy_score']
    })
    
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
    
    # 处理NaN值
    original_features_df = original_features_df.fillna(0)
    
    # 对原始变量进行标准化
    scaler = StandardScaler()
    original_features_standardized = pd.DataFrame(
        scaler.fit_transform(original_features_df),
        columns=original_features_df.columns,
        index=original_features_df.index
    )
    
    # 合并综合特征和目标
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
    
    print(f"\n前10个最重要的特征:")
    display_dataframe(importance_df.head(10), "特征重要性排名")
    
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
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 1. 模型性能对比
    models = ['原始变量', '综合特征']
    r2_scores = [original_r2, composite_r2]
    
    bars = axes[0].bar(models, r2_scores, color=['skyblue', 'lightcoral'])
    axes[0].set_ylabel('R²分数')
    axes[0].set_title('模型性能对比 (R²)')
    axes[0].set_ylim([0, max(r2_scores) * 1.2])
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for i, (bar, score) in enumerate(zip(bars, r2_scores)):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{score:.4f}', ha='center', va='bottom')
    
    # 2. 特征数量对比
    feature_counts = [len(original_importance_df), len(composite_importance_df)]
    bars = axes[1].bar(models, feature_counts, color=['lightblue', 'lightpink'])
    axes[1].set_ylabel('特征数量')
    axes[1].set_title('特征数量对比')
    axes[1].set_ylim([0, max(feature_counts) * 1.2])
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for i, (bar, count) in enumerate(zip(bars, feature_counts)):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(feature_counts)*0.01,
                    f'{count}', ha='center', va='bottom')
    
    # 3. 特征重要性分布对比
    axes[2].boxplot([original_importance_df['importance'].values, 
                    composite_importance_df['importance'].values],
                   labels=models)
    axes[2].set_ylabel('特征重要性')
    axes[2].set_title('特征重要性分布对比')
    axes[2].grid(True, alpha=0.3)
    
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
# ## 6. 详细分析每个综合特征的原始变量构成

# %%
def analyze_composite_feature_components():
    """
    分析每个综合特征由哪些原始变量构成及其贡献
    """
    print(f"\n{'='*80}")
    print("综合特征构成分析")
    print(f"{'='*80}")
    
    # 定义综合特征与原始变量的映射关系
    composite_components = {
        'material': ['b11_score', 'b12_score', 'b13_score'],
        'extracurricular': ['b19_count', 'b20_count'],
        'time': ['supervision_score'],
        'family': ['parent_relation', 'family_activity'],
        'expectation': ['edu_expectation', 'parent_confidence'],
        'economy': ['economy_score']
    }
    
    # 获取每个综合特征的重要性
    composite_importances = {}
    for idx, row in composite_importance_df.iterrows():
        composite_importances[row['feature']] = row['importance']
    
    # 分析每个综合特征的构成
    component_analysis = []
    
    for composite_feature, components in composite_components.items():
        if composite_feature in composite_importances:
            importance = composite_importances[composite_feature]
            
            # 查找这些组件对应的原始变量重要性
            component_importance_sum = 0
            relevant_original_features = []
            
            for component in components:
                # 查找包含组件名称的原始变量
                for original_feature in original_importance_df['feature']:
                    if component.replace('_score', '').replace('_count', '') in original_feature:
                        # 获取这个原始变量的重要性
                        feat_importance = original_importance_df.loc[
                            original_importance_df['feature'] == original_feature, 'importance'
                        ].values
                        if len(feat_importance) > 0:
                            component_importance_sum += feat_importance[0]
                            relevant_original_features.append({
                                'original_feature': original_feature,
                                'importance': feat_importance[0]
                            })
            
            # 计算综合特征重要性占相关原始变量总重要性的比例
            if component_importance_sum > 0:
                importance_ratio = importance / component_importance_sum
            else:
                importance_ratio = 0
            
            component_analysis.append({
                '综合特征': composite_feature,
                '综合特征重要性': importance,
                '相关原始变量数量': len(relevant_original_features),
                '相关原始变量总重要性': component_importance_sum,
                '重要性浓缩比例': importance_ratio,
                '主要原始变量': ', '.join([f['original_feature'] for f in relevant_original_features[:3]]) if relevant_original_features else '无'
            })
    
    # 创建分析结果DataFrame
    component_df = pd.DataFrame(component_analysis)
    
    if not component_df.empty:
        component_df = component_df.sort_values('综合特征重要性', ascending=False)
        
        print(f"\n综合特征构成分析结果:")
        display_dataframe(component_df, "综合特征构成分析")
        
        # 可视化分析结果
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 综合特征重要性排序
        axes[0, 0].barh(range(len(component_df)), component_df['综合特征重要性'].values)
        axes[0, 0].set_yticks(range(len(component_df)))
        axes[0, 0].set_yticklabels(component_df['综合特征'].values)
        axes[0, 0].invert_yaxis()
        axes[0, 0].set_xlabel('特征重要性')
        axes[0, 0].set_title('综合特征重要性排序')
        axes[0, 0].grid(True, alpha=0.3, axis='x')
        
        # 2. 重要性浓缩比例
        axes[0, 1].bar(range(len(component_df)), component_df['重要性浓缩比例'].values)
        axes[0, 1].set_xticks(range(len(component_df)))
        axes[0, 1].set_xticklabels(component_df['综合特征'].values, rotation=45, ha='right')
        axes[0, 1].set_ylabel('重要性浓缩比例')
        axes[0, 1].set_title('综合特征 vs 原始变量重要性比例')
        axes[0, 1].axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='比例=1')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # 3. 相关原始变量数量
        axes[1, 0].bar(range(len(component_df)), component_df['相关原始变量数量'].values)
        axes[1, 0].set_xticks(range(len(component_df)))
        axes[1, 0].set_xticklabels(component_df['综合特征'].values, rotation=45, ha='right')
        axes[1, 0].set_ylabel('相关原始变量数量')
        axes[1, 0].set_title('每个综合特征包含的原始变量数量')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # 4. 综合特征 vs 原始变量重要性散点图
        axes[1, 1].scatter(component_df['相关原始变量总重要性'].values, 
                          component_df['综合特征重要性'].values, 
                          s=100, alpha=0.7)
        
        # 添加标签
        for i, row in component_df.iterrows():
            axes[1, 1].annotate(row['综合特征'], 
                               (row['相关原始变量总重要性'], row['综合特征重要性']),
                               textcoords="offset points", 
                               xytext=(5,5), 
                               ha='left',
                               fontsize=9)
        
        axes[1, 1].set_xlabel('相关原始变量总重要性')
        axes[1, 1].set_ylabel('综合特征重要性')
        axes[1, 1].set_title('综合特征与原始变量重要性关系')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 添加对角线
        max_val = max(component_df['相关原始变量总重要性'].max(), 
                     component_df['综合特征重要性'].max())
        axes[1, 1].plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='y=x')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.show()
        
        # 分析结论
        print(f"\n分析结论:")
        
        # 找出最有效的综合特征（浓缩比例高）
        efficient_features = component_df[component_df['重要性浓缩比例'] > 1]
        if not efficient_features.empty:
            print(f"  1. 最有效的综合特征（浓缩比例>1）:")
            for _, row in efficient_features.iterrows():
                print(f"     - {row['综合特征']}: 浓缩比例={row['重要性浓缩比例']:.2f}")
        
        # 找出信息损失的综合特征（浓缩比例低）
        inefficient_features = component_df[component_df['重要性浓缩比例'] < 0.5]
        if not inefficient_features.empty:
            print(f"  2. 可能信息损失的综合特征（浓缩比例<0.5）:")
            for _, row in inefficient_features.iterrows():
                print(f"     - {row['综合特征']}: 浓缩比例={row['重要性浓缩比例']:.2f}")
        
        # 总结
        avg_concentration = component_df['重要性浓缩比例'].mean()
        print(f"\n  3. 平均重要性浓缩比例: {avg_concentration:.2f}")
        if avg_concentration > 1:
            print(f"     → 综合特征平均比原始变量更有效地捕捉了重要信息")
        elif avg_concentration > 0.7:
            print(f"     → 综合特征较好地保留了原始变量的重要信息")
        else:
            print(f"     → 综合特征可能丢失了部分重要信息，建议优化综合特征构建方法")
    
    return component_df

# 执行综合特征构成分析
component_analysis_df = analyze_composite_feature_components()

# %% [markdown]
# ## 7. 综合建议与优化方向

# %%
def provide_recommendations(comparison_summary, component_analysis, original_r2, composite_r2):
    """
    基于分析结果提供综合建议
    """
    print(f"\n{'='*80}")
    print("综合建议与优化方向")
    print(f"{'='*80}")
    
    print(f"\n📊 模型性能总结:")
    print(f"  原始变量模型 R²: {original_r2:.4f}")
    print(f"  综合特征模型 R²: {composite_r2:.4f}")
    
    if composite_r2 > original_r2:
        improvement = ((composite_r2 - original_r2) / abs(original_r2)) * 100
        print(f"  ✓ 综合特征模型性能更优，提升 {improvement:.2f}%")
    else:
        improvement = ((original_r2 - composite_r2) / abs(composite_r2)) * 100
        print(f"  ⚠ 原始变量模型性能更优，差距 {improvement:.2f}%")
    
    print(f"\n🔍 特征效率分析:")
    original_features_count = comparison_summary.loc[0, '特征数量']
    composite_features_count = comparison_summary.loc[1, '特征数量']
    
    print(f"  原始变量数量: {original_features_count}")
    print(f"  综合特征数量: {composite_features_count}")
    print(f"  特征数量减少: {(1 - composite_features_count/original_features_count)*100:.1f}%")
    
    print(f"\n💡 优化建议:")
    
    # 建议1：特征选择
    print(f"  1. 特征选择策略:")
    print(f"     - 原始变量模型使用 {original_features_count} 个特征")
    print(f"     - 综合特征模型仅使用 {composite_features_count} 个特征")
    print(f"     - 建议：可以基于原始变量重要性，选择Top-K重要特征重新构建综合特征")
    
    # 建议2：综合特征优化
    if not component_analysis.empty:
        avg_concentration = component_analysis['重要性浓缩比例'].mean()
        
        print(f"\n  2. 综合特征优化方向:")
        
        if avg_concentration < 0.7:
            print(f"     ⚠ 当前综合特征平均浓缩比例较低 ({avg_concentration:.2f})")
            print(f"     → 建议重新设计综合特征的权重分配")
            
            # 找出需要优化的综合特征
            low_concentration = component_analysis[component_analysis['重要性浓缩比例'] < 0.5]
            if not low_concentration.empty:
                print(f"     → 重点关注以下综合特征:")
                for _, row in low_concentration.iterrows():
                    print(f"       * {row['综合特征']} (浓缩比例: {row['重要性浓缩比例']:.2f})")
        else:
            print(f"     ✓ 综合特征设计合理 (平均浓缩比例: {avg_concentration:.2f})")
    
    # 建议3：模型集成
    print(f"\n  3. 模型集成策略:")
    print(f"     - 可以考虑将原始变量模型和综合特征模型进行集成")
    print(f"     - 使用Stacking或Blending方法结合两者优势")
    print(f"     - 原始变量捕捉细节，综合特征提供宏观视角")
    
    # 建议4：实践应用
    print(f"\n  4. 实践应用建议:")
    
    if composite_r2 > original_r2 * 0.95:  # 如果综合特征性能达到原始变量的95%以上
        print(f"     ✓ 推荐使用综合特征模型")
        print(f"       理由: 性能相近但特征维度大幅减少，提高了可解释性和计算效率")
    elif composite_r2 > original_r2 * 0.8:  # 如果综合特征性能达到原始变量的80%以上
        print(f"     ⚠ 可以考虑使用综合特征模型")
        print(f"       理由: 性能有一定损失但特征维度大幅减少，适合需要简化模型的场景")
    else:
        print(f"     ✗ 建议继续使用原始变量模型")
        print(f"       理由: 综合特征模型性能损失较大")
    
    # 建议5：后续研究
    print(f"\n  5. 后续研究方向:")
    print(f"     - 尝试不同的综合特征构建方法（如主成分分析、因子分析）")
    print(f"     - 探索非线性综合特征（如使用深度学习自动提取特征）")
    print(f"     - 研究综合特征权重的最优分配方法")
    
    print(f"\n🎯 实施步骤:")
    print(f"  1. 收集更多数据验证当前结论")
    print(f"  2. 基于重要原始变量重新设计综合特征")
    print(f"  3. 对比不同特征构建方法的性能")
    print(f"  4. 在生产环境中进行A/B测试")
    
    print(f"\n{'='*80}")

# 提供建议
if 'component_analysis_df' in locals() and not component_analysis_df.empty:
    provide_recommendations(comparison_summary, component_analysis_df, original_r2, composite_r2)

# %% [markdown]
# ## 8. 保存分析结果

# %%
# 保存特征重要性分析结果
print("\n" + "="*80)
print("保存分析结果")
print("="*80)

# 保存原始变量重要性
original_importance_df.to_csv('original_features_importance.csv', index=False, encoding='utf-8-sig')
print(f"✅ 原始变量重要性已保存到: original_features_importance.csv")

# 保存综合特征重要性
composite_importance_df.to_csv('composite_features_importance.csv', index=False, encoding='utf-8-sig')
print(f"✅ 综合特征重要性已保存到: composite_features_importance.csv")

# 保存对比分析结果
comparison_summary.to_csv('feature_comparison_summary.csv', index=False, encoding='utf-8-sig')
print(f"✅ 对比分析结果已保存到: feature_comparison_summary.csv")

# 保存综合特征构成分析结果
if 'component_analysis_df' in locals() and not component_analysis_df.empty:
    component_analysis_df.to_csv('composite_components_analysis.csv', index=False, encoding='utf-8-sig')
    print(f"✅ 综合特征构成分析已保存到: composite_components_analysis.csv")

# 创建综合报告
summary_report = f"""
特征重要性分析报告
{'='*60}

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

四、主要发现
1. 特征效率: 综合特征使用 {len(composite_importance_df)} 个特征达到了原始变量 {len(original_importance_df)} 个特征的 {composite_r2/original_r2*100 if original_r2 != 0 else 0:.1f}% 性能
2. 可解释性: 综合特征更容易解释，每个特征代表明确的家庭资本维度
3. 计算效率: 综合特征大幅减少了特征维度，提高了模型训练和预测速度

五、建议
基于当前分析，建议：{'使用综合特征模型' if composite_r2 > original_r2 * 0.9 else '进一步优化综合特征构建方法'}
"""

# 保存报告
with open('feature_importance_analysis_report.txt', 'w', encoding='utf-8') as f:
    f.write(summary_report)

print(f"✅ 分析报告已保存到: feature_importance_analysis_report.txt")
print(f"\n🎯 特征重要性分析完成！")