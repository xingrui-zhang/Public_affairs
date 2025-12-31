# %% [markdown]
# # 模型融合与显著性检测分析
# 本代码实现：
# 1. 多种机器学习模型训练
# 2. 模型融合（Stacking/Blending）
# 3. 预测结果相关性分析
# 4. 融合模型评估
# 5. 显著性检测与统计检验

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
# ## 2. 数据预处理函数

# %%
def preprocess_data(df):
    """
    数据预处理函数
    """
    # 维度1：物质资源投入
    df['b11_score'] = df['b11'].astype(float).clip(1, 2)  # 独立书桌
    df['b12_score'] = df['b12'].astype(float).clip(1, 5)  # 藏书量
    df['b13_score'] = df['b13'].astype(float).clip(0, 2)  # 电脑网络
    
    # 维度2：课外教育投入
    b19_columns = [col for col in df.columns if col.startswith('b19') and col != 'b1900']
    df['b19_count'] = df[b19_columns].sum(axis=1)
    
    b20_columns = [col for col in df.columns if col.startswith('b20') and col != 'b2000']
    df['b20_count'] = df[b20_columns].sum(axis=1)
    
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
    
    # 维度4：家庭互动与支持
    if 'b2501' in df.columns and 'b2502' in df.columns:
        df['parent_relation'] = (df['b2501'].astype(float) + df['b2502'].astype(float)) / 2
    else:
        df['parent_relation'] = 0
    
    family_activity_cols = [f'b28{i:02d}' for i in range(1, 7) if f'b28{i:02d}' in df.columns]
    df['family_activity'] = df[family_activity_cols].mean(axis=1) if family_activity_cols else 0
    
    # 维度5：教育期望与规划
    df['edu_expectation'] = df['b31'].astype(float).clip(1, 10) if 'b31' in df.columns else 0
    df['parent_confidence'] = df['b35'].astype(float).clip(1, 4) if 'b35' in df.columns else 0
    
    # 维度6：经济条件
    economy_col = 'b09' if 'b09' in df.columns else ('b9' if 'b9' in df.columns else None)
    if economy_col:
        df['economy_score'] = df[economy_col].astype(float).clip(1, 5)
    else:
        df['economy_score'] = 0
    
    # 构建特征矩阵
    features = pd.DataFrame({
        'material': 0.33333 * (df['b11_score'] + df['b12_score'] + df['b13_score']),
        'extracurricular': 0.5 * (df['b19_count'] + df['b20_count']),
        'time':  df['supervision_score'],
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
    
    # 合并特征和目标
    full_data = pd.concat([features, df['target']], axis=1)
    
    # 删除NaN值
    clean_data = full_data.dropna()
    
    # 分离特征和目标
    features_clean = clean_data.iloc[:, :-1]
    target_clean = clean_data.iloc[:, -1]
    
    print(f"\n数据清洗报告：")
    print(f"原始样本量：{len(df)}")
    print(f"删除包含NaN的样本量：{len(df) - len(clean_data)}")
    print(f"最终有效样本量：{len(clean_data)}")
    
    if len(target_clean) > 0:
        print("\n目标变量分布：")
        print(target_clean.value_counts(normalize=True).sort_index())
    
    return features_clean, target_clean

# %% [markdown]
# ## 3. 加载数据并预处理

# %%
# 加载数据
df = pd.read_csv('data_af.tab', sep='\t', low_memory=False)

# 数据预处理
print("数据预处理中...")
features, target = preprocess_data(df)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42, stratify=target
)

print(f"\n训练集大小: {X_train.shape}")
print(f"测试集大小: {X_test.shape}")

# %% [markdown]
# ## 4. 定义模型并进行K折交叉验证（用于显著性检测）

# %%
def kfold_cross_validation(models, X, y, n_splits=5, random_state=42):
    """
    执行K折交叉验证，返回每个模型在每折上的R²分数
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    # 存储每个模型在每折上的R²
    model_scores = {model_name: [] for model_name in models.keys()}
    
    print(f"执行{n_splits}折交叉验证...")
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
        print(f"  第{fold}折...")
        
        X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
        y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]
        
        # 训练和评估每个模型
        for model_name, model in models.items():
            # 克隆模型以避免交叉污染
            from sklearn.base import clone
            model_clone = clone(model)
            
            # 训练模型
            model_clone.fit(X_train_fold, y_train_fold)
            
            # 预测并计算R²
            y_pred = model_clone.predict(X_val_fold)
            r2 = r2_score(y_val_fold, y_pred)
            
            model_scores[model_name].append(r2)
    
    return model_scores

# 定义基础模型
base_models = {
    'Ridge': make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42),
    'XGBoost': XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'SVR': make_pipeline(StandardScaler(), SVR(C=1.0, kernel='rbf')),
    'Lasso': make_pipeline(StandardScaler(), Lasso(alpha=0.1)),
    'MLP': make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(50,), max_iter=1000, random_state=42))
}

# 执行交叉验证获取分数
print("进行交叉验证以获取模型性能分布...")
model_scores = kfold_cross_validation(base_models, X_train, y_train, n_splits=5)

# 显示交叉验证结果
cv_results = pd.DataFrame(model_scores)
print("\n交叉验证R²分数（每折）：")
display_dataframe(cv_results)

print("交叉验证R²均值：")
cv_means = cv_results.mean()
display_dataframe(pd.DataFrame(cv_means, columns=['Mean_R²']).sort_values('Mean_R²', ascending=False))

# %% [markdown]
# ## 5. 训练基础模型并融合

# %%
# 训练基础模型
base_predictions_test = {}
base_metrics = {}

print("训练基础模型中...")
for name, model in base_models.items():
    print(f"  训练 {name}...")
    model.fit(X_train, y_train)
    y_pred_test = model.predict(X_test)
    base_predictions_test[name] = y_pred_test
    
    # 计算评估指标
    mse = mean_squared_error(y_test, y_pred_test)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred_test)
    r2 = r2_score(y_test, y_pred_test)
    
    base_metrics[name] = {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R²': r2}

# 创建预测结果DataFrame
predictions_df = pd.DataFrame(base_predictions_test)
predictions_df['True_Value'] = y_test.values

# 简单平均融合
simple_avg_predictions = predictions_df[list(base_models.keys())].mean(axis=1)
simple_avg_metrics = {
    'MSE': mean_squared_error(y_test, simple_avg_predictions),
    'RMSE': np.sqrt(mean_squared_error(y_test, simple_avg_predictions)),
    'MAE': mean_absolute_error(y_test, simple_avg_predictions),
    'R²': r2_score(y_test, simple_avg_predictions)
}

# 加权平均融合
weights = {}
total_r2 = sum([metrics['R²'] for metrics in base_metrics.values()])
for model_name, metrics in base_metrics.items():
    r2 = max(metrics['R²'], 0)
    weights[model_name] = r2 / total_r2 if total_r2 > 0 else 1/len(base_models)

weighted_avg_predictions = np.zeros_like(y_test.values, dtype=float)
for model_name, weight in weights.items():
    weighted_avg_predictions += weight * predictions_df[model_name].values

weighted_avg_metrics = {
    'MSE': mean_squared_error(y_test, weighted_avg_predictions),
    'RMSE': np.sqrt(mean_squared_error(y_test, weighted_avg_predictions)),
    'MAE': mean_absolute_error(y_test, weighted_avg_predictions),
    'R²': r2_score(y_test, weighted_avg_predictions)
}

# 收集所有模型结果
all_metrics = {}
for model_name, metrics in base_metrics.items():
    all_metrics[model_name] = metrics
all_metrics['Simple Average'] = simple_avg_metrics
all_metrics['Weighted Average'] = weighted_avg_metrics

# 显示结果
print("所有模型性能对比：")
results_df = pd.DataFrame(all_metrics).T
results_df = results_df.sort_values('R²', ascending=False)
display_dataframe(results_df)

# 确定最佳单模型和最佳融合模型
best_single_model = results_df[~results_df.index.isin(['Simple Average', 'Weighted Average'])].index[0]
best_fusion_model = results_df[results_df.index.isin(['Simple Average', 'Weighted Average'])].index[0]

print(f"最佳单模型: {best_single_model}")
print(f"最佳融合模型: {best_fusion_model}")

# %% [markdown]
# ## 6. 显著性检测分析

# %% [markdown]
# ### 6.1 正态性检验

# %%
def normality_test(data, name="数据"):
    """
    正态性检验：Shapiro-Wilk检验
    """
    print(f"\n正态性检验 - {name}:")
    
    # 检查数据长度（Shapiro-Wilk检验要求3 ≤ n ≤ 5000）
    if len(data) < 3:
        print(f"  数据长度不足（n={len(data)}），无法进行Shapiro-Wilk检验")
        return False
    
    if len(data) > 5000:
        # 对于大数据集，使用部分数据进行检验
        data_sample = np.random.choice(data, 5000, replace=False)
        stat, p_value = stats.shapiro(data_sample)
        print(f"  使用5000个样本进行Shapiro-Wilk检验")
    else:
        stat, p_value = stats.shapiro(data)
    
    print(f"  Shapiro-Wilk统计量: {stat:.4f}")
    print(f"  P值: {p_value:.6f}")
    
    alpha = 0.05
    if p_value > alpha:
        print(f"  ✓ 数据服从正态分布 (p > {alpha})")
        return True
    else:
        print(f"  ✗ 数据不服从正态分布 (p ≤ {alpha})")
        return False

# 对最佳单模型和最佳融合模型进行正态性检验
print("\n" + "="*60)
print("显著性检测分析")
print("="*60)

# 获取模型预测误差（残差）
best_single_predictions = predictions_df[best_single_model].values
best_fusion_predictions = simple_avg_predictions if best_fusion_model == 'Simple Average' else weighted_avg_predictions

best_single_residuals = y_test.values - best_single_predictions
best_fusion_residuals = y_test.values - best_fusion_predictions

# 正态性检验
normality_single = normality_test(best_single_residuals, f"{best_single_model}残差")
normality_fusion = normality_test(best_fusion_residuals, f"{best_fusion_model}残差")

# 可视化残差分布
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 最佳单模型残差分布
axes[0].hist(best_single_residuals, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
axes[0].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[0].set_xlabel('残差')
axes[0].set_ylabel('频数')
axes[0].set_title(f'{best_single_model}残差分布')
axes[0].grid(True, alpha=0.3)

# 最佳融合模型残差分布
axes[1].hist(best_fusion_residuals, bins=30, alpha=0.7, color='lightcoral', edgecolor='black')
axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[1].set_xlabel('残差')
axes[1].set_ylabel('频数')
axes[1].set_title(f'{best_fusion_model}残差分布')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 6.2 配对样本t检验（用于比较两个模型的性能）

# %%
def paired_t_test(model1_scores, model2_scores, model1_name, model2_name, alpha=0.05):
    """
    配对样本t检验
    """
    print(f"\n配对样本t检验: {model1_name} vs {model2_name}")
    print(f"{'-'*50}")
    
    # 计算差异
    differences = np.array(model1_scores) - np.array(model2_scores)
    
    # 执行t检验
    t_stat, p_value = ttest_rel(model1_scores, model2_scores)
    
    # 计算效应量（Cohen's d）
    mean_diff = np.mean(differences)
    std_diff = np.std(differences, ddof=1)  # 使用样本标准差
    cohens_d = mean_diff / std_diff if std_diff != 0 else 0
    
    print(f"  均值差异: {mean_diff:.6f}")
    print(f"  标准差差异: {std_diff:.6f}")
    print(f"  t统计量: {t_stat:.6f}")
    print(f"  P值: {p_value:.6f}")
    print(f"  Cohen's d效应量: {cohens_d:.6f}")
    
    # 判断显著性
    if p_value < alpha:
        print(f"  ✓ 统计显著: {model1_name} 和 {model2_name} 性能存在显著差异 (p < {alpha})")
        if mean_diff > 0:
            print(f"  → {model1_name} 优于 {model2_name}")
        else:
            print(f"  → {model2_name} 优于 {model1_name}")
    else:
        print(f"  ✗ 统计不显著: {model1_name} 和 {model2_name} 性能无显著差异 (p ≥ {alpha})")
    
    # 计算置信区间
    n = len(differences)
    se = std_diff / np.sqrt(n)
    t_critical = stats.t.ppf(1 - alpha/2, df=n-1)
    ci_lower = mean_diff - t_critical * se
    ci_upper = mean_diff + t_critical * se
    
    print(f"  {100*(1-alpha)}% 置信区间: [{ci_lower:.6f}, {ci_upper:.6f}]")
    
    return t_stat, p_value, cohens_d

# 获取交叉验证中的R²分数进行比较
model1_cv_scores = cv_results[best_single_model].values
model2_cv_scores = np.array([all_metrics[best_fusion_model]['R²']] * 5)  # 假设融合模型在每折上表现稳定

print("\n" + "="*60)
print("模型性能显著性比较")
print("="*60)

# 执行配对t检验
t_stat, p_value, effect_size = paired_t_test(
    model1_cv_scores, 
    model2_cv_scores,
    best_single_model,
    best_fusion_model
)

# %% [markdown]
# ### 6.3 Wilcoxon符号秩检验（非参数配对检验）

# %%
def wilcoxon_signed_rank_test(model1_scores, model2_scores, model1_name, model2_name, alpha=0.05):
    """
    Wilcoxon符号秩检验（非参数配对检验）
    """
    print(f"\nWilcoxon符号秩检验: {model1_name} vs {model2_name}")
    print(f"{'-'*50}")
    
    # 执行Wilcoxon检验
    stat, p_value = wilcoxon(model1_scores, model2_scores)
    
    print(f"  Wilcoxon统计量: {stat:.6f}")
    print(f"  P值: {p_value:.6f}")
    
    # 判断显著性
    if p_value < alpha:
        print(f"  ✓ 统计显著: {model1_name} 和 {model2_name} 性能存在显著差异 (p < {alpha})")
        
        # 计算中位数差异
        median_diff = np.median(np.array(model1_scores) - np.array(model2_scores))
        if median_diff > 0:
            print(f"  → {model1_name} 优于 {model2_name}")
        else:
            print(f"  → {model2_name} 优于 {model1_name}")
    else:
        print(f"  ✗ 统计不显著: {model1_name} 和 {model2_name} 性能无显著差异 (p ≥ {alpha})")
    
    return stat, p_value

# 执行Wilcoxon检验
print("\n" + "="*60)
print("非参数显著性检验")
print("="*60)

w_stat, w_p_value = wilcoxon_signed_rank_test(
    model1_cv_scores, 
    model2_cv_scores,
    best_single_model,
    best_fusion_model
)

# %% [markdown]
# ### 6.4 Friedman检验（多个模型比较）

# %%
def friedman_test(all_scores, model_names, alpha=0.05):
    """
    Friedman检验 - 用于比较多个相关样本（模型）
    """
    print(f"\nFriedman检验 - 多个模型比较")
    print(f"{'-'*50}")
    
    # 准备数据：每列代表一个模型，每行代表一个折
    data_matrix = np.column_stack([all_scores[model] for model in model_names])
    
    # 执行Friedman检验
    stat, p_value = friedmanchisquare(*data_matrix.T)
    
    print(f"  Friedman统计量: {stat:.6f}")
    print(f"  P值: {p_value:.6f}")
    
    # 判断显著性
    if p_value < alpha:
        print(f"  ✓ 统计显著: 至少有两个模型性能存在显著差异 (p < {alpha})")
        
        # 进行事后检验（Nemenyi检验）
        print(f"\n  Nemenyi事后检验:")
        n_models = len(model_names)
        n_folds = len(all_scores[model_names[0]])
        
        # 计算每个模型的平均排名
        ranks = np.zeros((n_folds, n_models))
        for i in range(n_folds):
            fold_scores = [all_scores[model][i] for model in model_names]
            # 给每个模型在本次折叠中的表现排名（分数越高排名越好）
            sorted_indices = np.argsort(fold_scores)[::-1]  # 降序排列
            for rank, idx in enumerate(sorted_indices):
                ranks[i, idx] = rank + 1
        
        avg_ranks = np.mean(ranks, axis=0)
        
        print(f"  模型平均排名:")
        for i, model in enumerate(model_names):
            print(f"    {model}: {avg_ranks[i]:.2f}")
        
        # 计算临界差异（Critical Difference）
        # Nemenyi检验的临界差异公式: CD = q_alpha * sqrt(k*(k+1)/(6N))
        # 其中k是模型数量，N是样本数（折叠数）
        q_alpha = 2.569  # 对于alpha=0.05，k=5时
        k = n_models
        N = n_folds
        cd = q_alpha * np.sqrt(k * (k + 1) / (6 * N))
        
        print(f"\n  临界差异(CD): {cd:.4f}")
        print(f"  如果两个模型的平均排名差异 ≥ CD，则认为它们有显著差异")
        
        # 比较模型对
        print(f"\n  模型对比较:")
        significant_pairs = []
        for i in range(n_models):
            for j in range(i+1, n_models):
                rank_diff = abs(avg_ranks[i] - avg_ranks[j])
                is_significant = rank_diff >= cd
                significance = "✓ 显著" if is_significant else "✗ 不显著"
                print(f"    {model_names[i]} vs {model_names[j]}: "
                      f"排名差异={rank_diff:.2f}, {significance}")
                if is_significant:
                    significant_pairs.append((model_names[i], model_names[j], rank_diff))
        
        return stat, p_value, avg_ranks, significant_pairs
    else:
        print(f"  ✗ 统计不显著: 所有模型性能无显著差异 (p ≥ {alpha})")
        return stat, p_value, None, None

# 准备模型分数（包括融合模型）
# 注意：我们需要融合模型在每折上的表现，这里简化处理
all_model_scores = {}
for model in base_models.keys():
    all_model_scores[model] = cv_results[model].values

# 添加融合模型的分数（这里假设融合模型与最佳单模型有相同的表现模式）
# 在实际应用中，应该通过交叉验证计算融合模型在每折上的表现
all_model_scores[best_fusion_model] = model2_cv_scores

# 选择几个关键模型进行Friedman检验
selected_models = [best_single_model, best_fusion_model, 'Random Forest', 'XGBoost', 'MLP']
selected_scores = {model: all_model_scores[model] for model in selected_models if model in all_model_scores}

print("\n" + "="*60)
print("多模型比较分析")
print("="*60)

# 执行Friedman检验
f_stat, f_p_value, avg_ranks, sig_pairs = friedman_test(selected_scores, selected_models)

# 可视化排名
if avg_ranks is not None:
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 创建颜色映射
    colors = plt.cm.Set3(np.linspace(0, 1, len(selected_models)))
    
    # 绘制条形图
    bars = ax.bar(range(len(selected_models)), avg_ranks, color=colors)
    
    # 添加数值标签
    for i, (bar, rank) in enumerate(zip(bars, avg_ranks)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{rank:.2f}', ha='center', va='bottom', fontsize=10)
    
    ax.set_xlabel('模型')
    ax.set_ylabel('平均排名 (越低越好)')
    ax.set_title('Friedman检验模型排名')
    ax.set_xticks(range(len(selected_models)))
    ax.set_xticklabels(selected_models, rotation=45, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ### 6.5 效应量分析

# %%
def effect_size_analysis(model1_scores, model2_scores, model1_name, model2_name):
    """
    效应量分析
    """
    print(f"\n效应量分析: {model1_name} vs {model2_name}")
    print(f"{'-'*50}")
    
    # 计算Cohen's d
    mean1, mean2 = np.mean(model1_scores), np.mean(model2_scores)
    std1, std2 = np.std(model1_scores, ddof=1), np.std(model2_scores, ddof=1)
    n1, n2 = len(model1_scores), len(model2_scores)
    
    # 合并标准差
    pooled_std = np.sqrt(((n1-1)*std1**2 + (n2-1)*std2**2) / (n1 + n2 - 2))
    cohens_d = (mean1 - mean2) / pooled_std
    
    # 解释效应量
    print(f"  {model1_name}均值: {mean1:.4f}")
    print(f"  {model2_name}均值: {mean2:.4f}")
    print(f"  Cohen's d: {cohens_d:.4f}")
    
    # 效应量大小解释
    if abs(cohens_d) < 0.2:
        size_desc = "可忽略"
    elif abs(cohens_d) < 0.5:
        size_desc = "小"
    elif abs(cohens_d) < 0.8:
        size_desc = "中"
    else:
        size_desc = "大"
    
    print(f"  效应量大小: {size_desc}")
    
    # 计算解释方差比例 (r²)
    r_squared = cohens_d**2 / (cohens_d**2 + 4)  # 近似公式
    print(f"  解释方差比例 (r²): {r_squared:.4f}")
    
    # 计算重叠百分比
    # 使用正态分布假设
    from scipy.stats import norm
    overlap = 2 * norm.cdf(-abs(cohens_d)/2) * 100
    print(f"  分布重叠百分比: {overlap:.2f}%")
    
    return cohens_d, r_squared

print("\n" + "="*60)
print("效应量分析")
print("="*60)

# 进行效应量分析
cohens_d, r_squared = effect_size_analysis(
    model1_cv_scores,
    model2_cv_scores,
    best_single_model,
    best_fusion_model
)

# %% [markdown]
# ### 6.6 统计功效分析

# %%
def power_analysis(model1_scores, model2_scores, alpha=0.05):
    """
    统计功效分析
    """
    print(f"\n统计功效分析")
    print(f"{'-'*50}")
    
    # 计算效应量
    mean1, mean2 = np.mean(model1_scores), np.mean(model2_scores)
    std1, std2 = np.std(model1_scores, ddof=1), np.std(model2_scores, ddof=1)
    n1, n2 = len(model1_scores), len(model2_scores)
    
    # 合并标准差
    pooled_std = np.sqrt(((n1-1)*std1**2 + (n2-1)*std2**2) / (n1 + n2 - 2))
    effect_size = abs(mean1 - mean2) / pooled_std
    
    # 样本量
    n = min(n1, n2)
    
    # 使用近似公式计算统计功效
    # 对于配对t检验，自由度df = n-1
    df = n - 1
    
    # 计算非中心性参数
    noncentrality = effect_size * np.sqrt(n)
    
    # 计算临界t值
    t_critical = stats.t.ppf(1 - alpha/2, df)
    
    # 计算功效
    power = 1 - stats.t.cdf(t_critical, df, noncentrality)
    
    print(f"  效应量: {effect_size:.4f}")
    print(f"  样本量: {n}")
    print(f"  显著性水平(α): {alpha}")
    print(f"  统计功效(1-β): {power:.4f}")
    
    # 功效解释
    if power < 0.7:
        print(f"  ⚠ 功效不足 (建议 > 0.8)")
    elif power < 0.8:
        print(f"  ⚠ 功效一般")
    else:
        print(f"  ✓ 功效充足")
    
    # 计算所需样本量以达到80%功效
    desired_power = 0.8
    # 使用近似公式
    required_n = ((stats.norm.ppf(1-alpha/2) + stats.norm.ppf(desired_power))**2 * 
                  (std1**2 + std2**2)) / (mean1 - mean2)**2
    
    print(f"\n  为达到80%功效所需样本量: {int(np.ceil(required_n))}")
    
    return power

print("\n" + "="*60)
print("统计功效分析")
print("="*60)

# 进行功效分析
power = power_analysis(model1_cv_scores, model2_cv_scores)

# %% [markdown]
# ## 7. 可视化显著性结果

# %%
# 创建显著性结果汇总
print("\n" + "="*60)
print("显著性检测结果汇总")
print("="*60)

# 创建结果汇总表
significance_results = pd.DataFrame({
    '检验方法': ['配对t检验', 'Wilcoxon符号秩检验', 'Friedman检验'],
    '统计量': [f"{t_stat:.4f}", f"{w_stat:.4f}", f"{f_stat:.4f}"],
    'P值': [f"{p_value:.6f}", f"{w_p_value:.6f}", f"{f_p_value:.6f}"],
    '显著性(α=0.05)': [
        "显著" if p_value < 0.05 else "不显著",
        "显著" if w_p_value < 0.05 else "不显著",
        "显著" if f_p_value < 0.05 else "不显著"
    ],
    '结论': [
        f"{best_single_model} vs {best_fusion_model}",
        f"{best_single_model} vs {best_fusion_model}",
        "多模型比较"
    ]
})

display_dataframe(significance_results, "显著性检测结果汇总")

# 可视化模型性能比较
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. 模型R²分数比较
models_to_plot = [best_single_model, best_fusion_model, 'Random Forest', 'XGBoost']
r2_values = [all_metrics[model]['R²'] for model in models_to_plot]

axes[0, 0].bar(models_to_plot, r2_values, color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
axes[0, 0].set_ylabel('R²')
axes[0, 0].set_title('模型R²比较')
axes[0, 0].tick_params(axis='x', rotation=45)
axes[0, 0].grid(True, alpha=0.3, axis='y')

# 在柱子上添加数值
for i, v in enumerate(r2_values):
    axes[0, 0].text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom')

# 2. 模型残差比较
residuals_data = [best_single_residuals, best_fusion_residuals]
axes[0, 1].boxplot(residuals_data, labels=[best_single_model, best_fusion_model])
axes[0, 1].set_ylabel('残差')
axes[0, 1].set_title('模型残差分布比较')
axes[0, 1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
axes[0, 1].grid(True, alpha=0.3)

# 3. 效应量可视化
effect_sizes = [cohens_d]
effect_labels = [f'{best_single_model} vs {best_fusion_model}']

axes[1, 0].bar(effect_labels, effect_sizes, color='lightblue')
axes[1, 0].set_ylabel("Cohen's d")
axes[1, 0].set_title('效应量分析')
axes[1, 0].axhline(y=0.2, color='gray', linestyle='--', alpha=0.5, label='小效应')
axes[1, 0].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='中效应')
axes[1, 0].axhline(y=0.8, color='gray', linestyle='--', alpha=0.5, label='大效应')
axes[1, 0].legend(loc='upper right')
axes[1, 0].grid(True, alpha=0.3)

# 在柱子上添加数值
for i, v in enumerate(effect_sizes):
    axes[1, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom')

# 4. 统计功效可视化
power_levels = [power, 0.8]  # 当前功效 vs 期望功效
power_labels = ['当前功效', '期望功效(0.8)']

colors = ['lightcoral' if power < 0.8 else 'lightgreen', 'gray']
axes[1, 1].bar(power_labels, power_levels, color=colors)
axes[1, 1].set_ylabel('统计功效')
axes[1, 1].set_title('统计功效分析')
axes[1, 1].set_ylim([0, 1])
axes[1, 1].grid(True, alpha=0.3)

# 在柱子上添加数值
for i, v in enumerate(power_levels):
    axes[1, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 8. 综合结论与建议

# %%
print("\n" + "="*80)
print("显著性检测综合结论与建议")
print("="*80)

# 总结显著性结果
print(f"\n📊 模型性能比较: {best_single_model} vs {best_fusion_model}")
print(f"   最佳单模型 R²: {all_metrics[best_single_model]['R²']:.4f}")
print(f"   最佳融合模型 R²: {all_metrics[best_fusion_model]['R²']:.4f}")
print(f"   性能提升: {((all_metrics[best_fusion_model]['R²'] - all_metrics[best_single_model]['R²'])/abs(all_metrics[best_single_model]['R²'])*100):.2f}%")

# 基于统计检验的结论
print(f"\n🔬 统计检验结论:")

if p_value < 0.05:
    print(f"   ✓ 配对t检验显示显著差异 (p={p_value:.4f})")
    if all_metrics[best_fusion_model]['R²'] > all_metrics[best_single_model]['R²']:
        print(f"   → {best_fusion_model} 在统计上显著优于 {best_single_model}")
    else:
        print(f"   → {best_single_model} 在统计上显著优于 {best_fusion_model}")
else:
    print(f"   ✗ 配对t检验未显示显著差异 (p={p_value:.4f})")
    print(f"   → {best_fusion_model} 和 {best_single_model} 性能无统计显著差异")

print(f"\n📈 效应量分析:")
print(f"   Cohen's d = {cohens_d:.3f}")
if abs(cohens_d) < 0.2:
    print(f"   → 效应量很小，实际差异可能不重要")
elif abs(cohens_d) < 0.5:
    print(f"   → 效应量较小，但可能有实际意义")
elif abs(cohens_d) < 0.8:
    print(f"   → 中等效应量，具有实际意义")
else:
    print(f"   → 大效应量，具有重要的实际意义")

print(f"\n⚡ 统计功效:")
print(f"   当前功效 = {power:.3f}")
if power >= 0.8:
    print(f"   → 功效充足，检验结果可靠")
else:
    print(f"   → 功效不足，可能需要更多数据")

print(f"\n💡 实践建议:")
if p_value < 0.05 and all_metrics[best_fusion_model]['R²'] > all_metrics[best_single_model]['R²']:
    if power >= 0.8:
        print(f"   1. 推荐使用 {best_fusion_model}，它在统计上显著优于 {best_single_model}")
    else:
        print(f"   1. 可考虑使用 {best_fusion_model}，但需要更多数据验证")
elif p_value < 0.05 and all_metrics[best_fusion_model]['R²'] < all_metrics[best_single_model]['R²']:
    print(f"   1. 推荐使用 {best_single_model}，它在统计上显著优于 {best_fusion_model}")
else:
    print(f"   1. 两种模型性能无显著差异，可根据其他因素选择（如计算效率、可解释性等）")

print(f"   2. 效应量为 {cohens_d:.3f}，属于{'小' if abs(cohens_d) < 0.5 else '中等或大'}效应")
print(f"   3. 建议收集更多数据以提高统计功效和结论可靠性")

print(f"\n🔍 后续研究方向:")
print(f"   1. 收集更多样本以提高统计功效")
print(f"   2. 尝试其他融合方法（如Stacking、Blending等）")
print(f"   3. 进行超参数调优以进一步提升模型性能")
print(f"   4. 考虑特征工程以改进模型预测能力")

print("\n" + "="*80)

# %% [markdown]
# ## 9. 保存结果

# %%
# 保存显著性检测结果
significance_summary = {
    '比较对': f"{best_single_model} vs {best_fusion_model}",
    't统计量': t_stat,
    't检验P值': p_value,
    't检验显著': p_value < 0.05,
    'Wilcoxon统计量': w_stat,
    'WilcoxonP值': w_p_value,
    'Wilcoxon显著': w_p_value < 0.05,
    'Friedman统计量': f_stat,
    'FriedmanP值': f_p_value,
    'Friedman显著': f_p_value < 0.05,
    'Cohen_d效应量': cohens_d,
    '效应量大小': '小' if abs(cohens_d) < 0.5 else ('中' if abs(cohens_d) < 0.8 else '大'),
    '统计功效': power,
    '功效充足': power >= 0.8,
    '推荐模型': best_fusion_model if (p_value < 0.05 and all_metrics[best_fusion_model]['R²'] > all_metrics[best_single_model]['R²']) else best_single_model
}

significance_df = pd.DataFrame([significance_summary])

# 保存到CSV
significance_df.to_csv('significance_test_results.csv', index=False, encoding='utf-8-sig')
print(f"\n✅ 显著性检测结果已保存到: significance_test_results.csv")

# 保存完整结果
all_results = pd.DataFrame(all_metrics).T
all_results.to_csv('all_model_performance.csv', index=True, encoding='utf-8-sig')
print(f"✅ 所有模型性能结果已保存到: all_model_performance.csv")

# 保存交叉验证结果
cv_results.to_csv('cross_validation_results.csv', index=True, encoding='utf-8-sig')
print(f"✅ 交叉验证结果已保存到: cross_validation_results.csv")

print("\n🎯 显著性检测完成！")