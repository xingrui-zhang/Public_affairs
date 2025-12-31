# %% [markdown]
# # 模型融合与相关性分析
# 本代码实现：
# 1. 多种机器学习模型训练
# 2. 模型融合（Stacking/Blending）
# 3. 预测结果相关性分析
# 4. 融合模型评估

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
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

# %% [markdown]
# ## 2. 数据预处理函数（复用原有代码）

# %%
def preprocess_data(df):
    """
    数据预处理函数 - 复用原有特征工程逻辑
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
    # 家长督促频率（b24a系列为妈妈，b24b系列为爸爸）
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
    # 亲子关系
    if 'b2501' in df.columns and 'b2502' in df.columns:
        df['parent_relation'] = (df['b2501'].astype(float) + df['b2502'].astype(float)) / 2
    else:
        df['parent_relation'] = 0
    
    # 共同活动
    family_activity_cols = [f'b28{i:02d}' for i in range(1, 7) if f'b28{i:02d}' in df.columns]
    df['family_activity'] = df[family_activity_cols].mean(axis=1) if family_activity_cols else 0
    
    # 维度5：教育期望与规划
    # 教育期望（b31）
    df['edu_expectation'] = df['b31'].astype(float).clip(1, 10) if 'b31' in df.columns else 0
    
    # 父母信心（b35）
    df['parent_confidence'] = df['b35'].astype(float).clip(1, 4) if 'b35' in df.columns else 0
    
    # 维度6：经济条件
    # 注意：字段名可能是'b09'或'b9'，检查哪个存在
    economy_col = 'b09' if 'b09' in df.columns else ('b9' if 'b9' in df.columns else None)
    if economy_col:
        df['economy_score'] = df[economy_col].astype(float).clip(1, 5)
    else:
        df['economy_score'] = 0
    
    # 构建特征矩阵
    features = pd.DataFrame({
        'material': 0.2 * (df['b11_score'] + df['b12_score'] + df['b13_score']),
        'extracurricular': 0.2 * (df['b19_count'] + df['b20_count']),
        'time': 0.2 * df['supervision_score'],
        'family': 0.2 * (df['parent_relation'] + df['family_activity']),
        'expectation': 0.15 * (df['edu_expectation'] + df['parent_confidence']),
        'economy': 0.05 * df['economy_score']
    })
    
    # 目标变量处理（c12为班级排名）
    if 'c12' in df.columns:
        df['target'] = (
            df['c12']
            .round()
            .astype(float)
            .clip(1, 5)
        )
    else:
        # 如果没有c12，使用默认值
        df['target'] = 3.0
    
    # 合并特征和目标
    full_data = pd.concat([features, df['target']], axis=1)
    
    # 删除NaN值
    clean_data = full_data.dropna()
    
    # 分离特征和目标
    features_clean = clean_data.iloc[:, :-1]
    target_clean = clean_data.iloc[:, -1]
    
    # 数据清洗报告
    print(f"\n数据清洗报告：")
    print(f"原始样本量：{len(df)}")
    print(f"删除包含NaN的样本量：{len(df) - len(clean_data)}")
    print(f"最终有效样本量：{len(clean_data)}")
    
    # 目标变量分布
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
# ## 4. 定义并训练多个基础模型

# %%
# 定义多个基础模型
base_models = {
    'Ridge': make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42),
    'XGBoost': XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'SVR': make_pipeline(StandardScaler(), SVR(C=1.0, kernel='rbf')),
    'Lasso': make_pipeline(StandardScaler(), Lasso(alpha=0.1)),
    'MLP': make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(50,), max_iter=1000, random_state=42))
}

# 训练基础模型并存储预测结果
base_predictions_train = {}
base_predictions_test = {}
base_metrics = {}

print("训练基础模型中...")
for name, model in base_models.items():
    print(f"  训练 {name}...")
    
    # 训练模型
    model.fit(X_train, y_train)
    
    # 训练集预测
    y_pred_train = model.predict(X_train)
    base_predictions_train[name] = y_pred_train
    
    # 测试集预测
    y_pred_test = model.predict(X_test)
    base_predictions_test[name] = y_pred_test
    
    # 计算评估指标
    mse = mean_squared_error(y_test, y_pred_test)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred_test)
    r2 = r2_score(y_test, y_pred_test)
    
    base_metrics[name] = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2
    }

# 展示基础模型性能
print("\n基础模型性能对比：")
metrics_df = pd.DataFrame(base_metrics).T
metrics_df = metrics_df.sort_values('R²', ascending=False)
print(metrics_df)
print("\n")

# %% [markdown]
# ## 5. 模型预测结果相关性分析

# %%
# 创建预测结果DataFrame
predictions_df = pd.DataFrame(base_predictions_test)

# 添加真实值
predictions_df['True_Value'] = y_test.values

print("\n各模型预测结果统计：")
print(predictions_df.describe())

# %% [markdown]
# ### 5.1 计算预测结果之间的相关系数矩阵

# %%
# 计算相关系数矩阵
correlation_matrix = predictions_df.corr()

print("各模型预测结果相关性矩阵：")
print(correlation_matrix)

# 可视化相关性矩阵
plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('模型预测结果相关性热图', fontsize=16)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 5.2 模型预测结果与真实值的相关性

# %%
# 计算每个模型预测结果与真实值的相关性
true_correlations = {}
for model in base_models.keys():
    corr = np.corrcoef(predictions_df[model], predictions_df['True_Value'])[0, 1]
    true_correlations[model] = corr

# 创建相关性DataFrame
true_corr_df = pd.DataFrame(list(true_correlations.items()), 
                           columns=['Model', 'Correlation_with_True'])
true_corr_df = true_corr_df.sort_values('Correlation_with_True', ascending=False)

print("各模型预测结果与真实值的相关性：")
print(true_corr_df)

# 可视化
plt.figure(figsize=(10, 6))
bars = plt.bar(true_corr_df['Model'], true_corr_df['Correlation_with_True'], 
               color=sns.color_palette('viridis', len(true_corr_df)))
plt.xlabel('模型', fontsize=12)
plt.ylabel('与真实值的相关系数', fontsize=12)
plt.title('各模型预测结果与真实值的相关性', fontsize=14)
plt.xticks(rotation=45, ha='right')
plt.ylim(0, 1)

# 在柱子上添加数值
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
             f'{height:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 5.3 模型预测结果散点图矩阵

# %%
# 选择相关性最高的几个模型进行散点图分析
top_models = true_corr_df['Model'].head(4).tolist() + ['True_Value']
scatter_data = predictions_df[top_models]

print(f"\n散点图矩阵分析（选择相关性最高的{len(top_models)-1}个模型）：")
print(", ".join([m for m in top_models if m != 'True_Value']))

# 绘制散点图矩阵
sns.pairplot(scatter_data, diag_kind='kde', plot_kws={'alpha': 0.6})
plt.suptitle('模型预测结果散点图矩阵', y=1.02, fontsize=16)
plt.show()

# %% [markdown]
# ## 6. 模型融合方法

# %% [markdown]
# ### 6.1 简单平均融合

# %%
# 简单平均融合
print("简单平均融合...")
simple_avg_predictions = predictions_df[list(base_models.keys())].mean(axis=1)

# 计算简单平均融合的评估指标
simple_avg_mse = mean_squared_error(y_test, simple_avg_predictions)
simple_avg_rmse = np.sqrt(simple_avg_mse)
simple_avg_mae = mean_absolute_error(y_test, simple_avg_predictions)
simple_avg_r2 = r2_score(y_test, simple_avg_predictions)

print(f"简单平均融合结果:")
print(f"  MSE: {simple_avg_mse:.4f}")
print(f"  RMSE: {simple_avg_rmse:.4f}")
print(f"  MAE: {simple_avg_mae:.4f}")
print(f"  R²: {simple_avg_r2:.4f}")

# %% [markdown]
# ### 6.2 加权平均融合（基于模型性能）

# %%
# 加权平均融合（权重基于R²分数）
print("\n加权平均融合（基于R²权重）...")

# 计算权重（归一化的R²分数）
weights = {}
total_r2 = sum([metrics['R²'] for metrics in base_metrics.values()])
for model_name, metrics in base_metrics.items():
    # 如果R²为负，设为0
    r2 = max(metrics['R²'], 0)
    weights[model_name] = r2 / total_r2 if total_r2 > 0 else 1/len(base_models)

print("各模型权重：")
for model, weight in weights.items():
    print(f"  {model}: {weight:.4f}")

# 计算加权平均预测
weighted_avg_predictions = np.zeros_like(y_test.values, dtype=float)
for model_name, weight in weights.items():
    weighted_avg_predictions += weight * predictions_df[model_name].values

# 计算加权平均融合的评估指标
weighted_avg_mse = mean_squared_error(y_test, weighted_avg_predictions)
weighted_avg_rmse = np.sqrt(weighted_avg_mse)
weighted_avg_mae = mean_absolute_error(y_test, weighted_avg_predictions)
weighted_avg_r2 = r2_score(y_test, weighted_avg_predictions)

print(f"\n加权平均融合结果:")
print(f"  MSE: {weighted_avg_mse:.4f}")
print(f"  RMSE: {weighted_avg_rmse:.4f}")
print(f"  MAE: {weighted_avg_mae:.4f}")
print(f"  R²: {weighted_avg_r2:.4f}")

# %% [markdown]
# ### 6.3 Stacking融合（使用元学习器）

# %%
print("\nStacking融合...")

# 准备Stacking训练数据（使用交叉验证避免过拟合）
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# 创建用于Stacking的训练数据
stack_train = np.zeros((X_train.shape[0], len(base_models)))
stack_test = np.zeros((X_test.shape[0], len(base_models)))

# 使用交叉验证生成Stacking训练数据
for i, (train_idx, val_idx) in enumerate(kf.split(X_train)):
    X_train_fold, X_val_fold = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_train_fold, y_val_fold = y_train.iloc[train_idx], y_train.iloc[val_idx]
    
    # 在每个fold上训练基础模型
    fold_predictions = []
    for j, (model_name, model) in enumerate(base_models.items()):
        model.fit(X_train_fold, y_train_fold)
        pred = model.predict(X_val_fold)
        stack_train[val_idx, j] = pred
        
        # 在完整训练集上训练以预测测试集
        model.fit(X_train, y_train)
        if i == 0:  # 只在第一次折叠时计算
            stack_test[:, j] += model.predict(X_test)

# 平均测试集预测
stack_test = stack_test / kf.n_splits

# 创建元学习器（线性回归）
meta_learner = LinearRegression()

# 训练元学习器
meta_learner.fit(stack_train, y_train)

# 使用元学习器进行预测
stacking_predictions = meta_learner.predict(stack_test)

# 计算Stacking融合的评估指标
stacking_mse = mean_squared_error(y_test, stacking_predictions)
stacking_rmse = np.sqrt(stacking_mse)
stacking_mae = mean_absolute_error(y_test, stacking_predictions)
stacking_r2 = r2_score(y_test, stacking_predictions)

print(f"Stacking融合结果:")
print(f"  MSE: {stacking_mse:.4f}")
print(f"  RMSE: {stacking_rmse:.4f}")
print(f"  MAE: {stacking_mae:.4f}")
print(f"  R²: {stacking_r2:.4f}")

# 显示元学习器权重（各基础模型的重要性）
meta_weights = pd.DataFrame({
    'Model': list(base_models.keys()),
    'Meta_Weight': meta_learner.coef_
}).sort_values('Meta_Weight', ascending=False)

print("\n元学习器权重（各基础模型在融合中的重要性）：")
print(meta_weights)

# %% [markdown]
# ### 6.4 选择性融合（基于相关性）

# %%
print("\n选择性融合（基于相关性分析）...")

# 选择相关性适中的模型进行融合（避免高度相关的模型）
# 计算模型间的平均相关性（排除自身）
model_correlations = {}
for model in base_models.keys():
    # 计算该模型与其他所有模型的相关性平均值
    other_models = [m for m in base_models.keys() if m != model]
    avg_corr = correlation_matrix.loc[model, other_models].mean()
    model_correlations[model] = avg_corr

# 选择相关性适中的模型（避免过高或过低）
correlation_df = pd.DataFrame(list(model_correlations.items()), 
                             columns=['Model', 'Avg_Correlation_with_Others'])
correlation_df = correlation_df.sort_values('Avg_Correlation_with_Others')

print("各模型与其他模型的平均相关性：")
print(correlation_df)

# 选择相关性适中的模型（例如，相关性在0.5-0.8之间）
selected_models = correlation_df[
    (correlation_df['Avg_Correlation_with_Others'] >= 0.5) & 
    (correlation_df['Avg_Correlation_with_Others'] <= 0.8)
]['Model'].tolist()

if len(selected_models) < 2:
    # 如果没有符合条件的模型，选择相关性最高的3个模型
    selected_models = correlation_df.head(3)['Model'].tolist()

print(f"\n选择用于融合的模型: {', '.join(selected_models)}")

# 对选定的模型进行简单平均融合
selected_avg_predictions = predictions_df[selected_models].mean(axis=1)

# 计算选择性融合的评估指标
selected_avg_mse = mean_squared_error(y_test, selected_avg_predictions)
selected_avg_rmse = np.sqrt(selected_avg_mse)
selected_avg_mae = mean_absolute_error(y_test, selected_avg_predictions)
selected_avg_r2 = r2_score(y_test, selected_avg_predictions)

print(f"选择性融合结果:")
print(f"  MSE: {selected_avg_mse:.4f}")
print(f"  RMSE: {selected_avg_rmse:.4f}")
print(f"  MAE: {selected_avg_mae:.4f}")
print(f"  R²: {selected_avg_r2:.4f}")

# %% [markdown]
# ## 7. 融合模型性能对比

# %%
# 收集所有融合方法的评估结果
fusion_results = {
    '简单平均融合': {
        'MSE': simple_avg_mse,
        'RMSE': simple_avg_rmse,
        'MAE': simple_avg_mae,
        'R²': simple_avg_r2
    },
    '加权平均融合': {
        'MSE': weighted_avg_mse,
        'RMSE': weighted_avg_rmse,
        'MAE': weighted_avg_mae,
        'R²': weighted_avg_r2
    },
    'Stacking融合': {
        'MSE': stacking_mse,
        'RMSE': stacking_rmse,
        'MAE': stacking_mae,
        'R²': stacking_r2
    },
    '选择性融合': {
        'MSE': selected_avg_mse,
        'RMSE': selected_avg_rmse,
        'MAE': selected_avg_mae,
        'R²': selected_avg_r2
    }
}

# 添加最佳单模型作为对比
best_single_model = metrics_df.index[0]
fusion_results[f'最佳单模型({best_single_model})'] = {
    'MSE': base_metrics[best_single_model]['MSE'],
    'RMSE': base_metrics[best_single_model]['RMSE'],
    'MAE': base_metrics[best_single_model]['MAE'],
    'R²': base_metrics[best_single_model]['R²']
}

# 创建结果DataFrame
fusion_results_df = pd.DataFrame(fusion_results).T
fusion_results_df = fusion_results_df.sort_values('R²', ascending=False)

print("\n融合模型性能对比：")
print(fusion_results_df)

# %% [markdown]
# ## 8. 可视化对比结果

# %%
# 可视化融合模型性能对比
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. R²对比
axes[0, 0].bar(fusion_results_df.index, fusion_results_df['R²'], color='skyblue')
axes[0, 0].set_title('各模型R²对比', fontsize=14)
axes[0, 0].set_ylabel('R²')
axes[0, 0].tick_params(axis='x', rotation=45)
axes[0, 0].axhline(y=fusion_results_df['R²'].max(), color='r', linestyle='--', alpha=0.5)

# 2. RMSE对比
axes[0, 1].bar(fusion_results_df.index, fusion_results_df['RMSE'], color='lightcoral')
axes[0, 1].set_title('各模型RMSE对比', fontsize=14)
axes[0, 1].set_ylabel('RMSE')
axes[0, 1].tick_params(axis='x', rotation=45)
axes[0, 1].axhline(y=fusion_results_df['RMSE'].min(), color='g', linestyle='--', alpha=0.5)

# 3. MAE对比
axes[1, 0].bar(fusion_results_df.index, fusion_results_df['MAE'], color='lightgreen')
axes[1, 0].set_title('各模型MAE对比', fontsize=14)
axes[1, 0].set_ylabel('MAE')
axes[1, 0].tick_params(axis='x', rotation=45)
axes[1, 0].axhline(y=fusion_results_df['MAE'].min(), color='g', linestyle='--', alpha=0.5)

# 4. 预测值与真实值散点图（最佳融合模型）
best_fusion_model = fusion_results_df.index[0]
if '简单平均' in best_fusion_model:
    best_predictions = simple_avg_predictions
elif '加权平均' in best_fusion_model:
    best_predictions = weighted_avg_predictions
elif 'Stacking' in best_fusion_model:
    best_predictions = stacking_predictions
elif '选择性' in best_fusion_model:
    best_predictions = selected_avg_predictions
else:
    # 如果是单模型
    best_predictions = predictions_df[best_single_model]

axes[1, 1].scatter(y_test, best_predictions, alpha=0.6, edgecolors='w', linewidth=0.5)
axes[1, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[1, 1].set_xlabel('真实值')
axes[1, 1].set_ylabel('预测值')
axes[1, 1].set_title(f'{best_fusion_model}预测结果', fontsize=14)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 9. 相关性分析与模型选择建议

# %%
print("=" * 70)
print("模型融合与相关性分析总结")
print("=" * 70)

# 最佳模型
best_model_name = fusion_results_df.index[0]
best_model_r2 = fusion_results_df.loc[best_model_name, 'R²']

print(f"\n🎯 最佳模型: {best_model_name}")
print(f"   最佳R²: {best_model_r2:.4f}")

# 融合效果分析
best_single_r2 = base_metrics[best_single_model]['R²']
improvement = ((best_model_r2 - best_single_r2) / best_single_r2) * 100

print(f"\n📈 融合效果:")
print(f"   最佳单模型({best_single_model}) R²: {best_single_r2:.4f}")
print(f"   最佳融合模型相对于最佳单模型的提升: {improvement:.2f}%")

# 相关性分析结论
print(f"\n🔗 相关性分析结论:")
print(f"   1. 模型间平均相关性: {correlation_matrix.values[np.triu_indices_from(correlation_matrix, k=1)].mean():.3f}")
print(f"   2. 最高相关性模型对: {correlation_matrix.stack().idxmax()[0]} & {correlation_matrix.stack().idxmax()[1]} "
      f"(r = {correlation_matrix.stack().max():.3f})")
print(f"   3. 最低相关性模型对: {correlation_matrix.replace(1, np.nan).stack().idxmin()[0]} & "
      f"{correlation_matrix.replace(1, np.nan).stack().idxmin()[1]} "
      f"(r = {correlation_matrix.replace(1, np.nan).stack().min():.3f})")

# 模型选择建议
print(f"\n💡 模型选择建议:")
print("   1. 如果追求最高精度: 使用Stacking融合方法")
print("   2. 如果考虑计算效率: 使用简单平均融合")
print("   3. 如果希望模型可解释: 使用单个最佳模型({})".format(best_single_model))
print("   4. 如果模型多样性重要: 选择相关性较低的模型组合")

# 各模型优缺点总结
print(f"\n📊 各模型特点总结:")
for i, (model_name, metrics) in enumerate(base_metrics.items(), 1):
    corr_with_true = true_correlations.get(model_name, 0)
    print(f"   {i}. {model_name:<20} R²: {metrics['R²']:.4f} | "
          f"与真实值相关性: {corr_with_true:.3f}")

print("\n" + "=" * 70)

# %% [markdown]
# ## 10. 保存预测结果

# %%
# 保存预测结果供进一步分析
output_data = pd.DataFrame({
    'True_Value': y_test.values,
    'Best_Single_Model': predictions_df[best_single_model].values,
    'Simple_Average': simple_avg_predictions.values if hasattr(simple_avg_predictions, 'values') else simple_avg_predictions,
    'Weighted_Average': weighted_avg_predictions,
    'Stacking': stacking_predictions,
    'Selective_Average': selected_avg_predictions.values if hasattr(selected_avg_predictions, 'values') else selected_avg_predictions
})

# 添加所有单模型预测
for model_name in base_models.keys():
    output_data[f'Single_{model_name}'] = predictions_df[model_name].values

# 保存到CSV
output_file = 'model_fusion_predictions.csv'
output_data.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"\n✅ 预测结果已保存到: {output_file}")

# 保存模型性能总结
summary_data = {
    'Model': list(base_metrics.keys()) + list(fusion_results.keys()),
    'R²': [base_metrics[m]['R²'] for m in base_metrics.keys()] + 
          [fusion_results[m]['R²'] for m in fusion_results.keys()],
    'RMSE': [base_metrics[m]['RMSE'] for m in base_metrics.keys()] + 
            [fusion_results[m]['RMSE'] for m in fusion_results.keys()],
    'Type': ['Single'] * len(base_models) + ['Fusion'] * len(fusion_results)
}

summary_df = pd.DataFrame(summary_data)
summary_file = 'model_performance_summary.csv'
summary_df.to_csv(summary_file, index=False, encoding='utf-8-sig')
print(f"✅ 模型性能总结已保存到: {summary_file}")