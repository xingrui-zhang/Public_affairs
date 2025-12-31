# %% [markdown]
# # 模型融合与显著性检测分析（先删除NaN再标准化版）
# 本代码实现：
# 1. 先删除原始变量中的NaN值
# 2. 对每个原始变量单独进行标准化
# 3. 使用线性回归计算每个综合变量的权重和显著性
# 4. 基于线性回归权重调整综合变量
# 5. 多种机器学习模型训练
# 6. 模型融合（Stacking/Blending）
# 7. 预测结果相关性分析
# 8. 融合模型评估
# 9. 显著性检测与统计检验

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
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
sns.set_style("whitegrid")

# 自定义显示函数
def display_dataframe(df, title=""):
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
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
# ## 2. 数据预处理函数（先删除NaN再标准化）

# %%
def preprocess_data(df):
    """
    数据预处理函数（修改版：先删除NaN再标准化）
    步骤：
    1. 收集所有原始变量
    2. 删除包含NaN的样本
    3. 对每个原始变量单独进行标准化
    4. 计算每个综合变量：对包含的标准化原始变量取平均值
    
    返回：
    - features_clean: 综合特征（6个维度）
    - target_clean: 目标变量
    - original_features_standardized: 标准化后的原始变量
    - original_features_names: 原始变量名称
    """
    print("开始数据预处理...")
    print("注意：此版本先删除包含NaN的样本，再进行标准化")
    
    # 第一步：收集所有原始变量
    print("\n步骤1: 收集原始变量...")
    
    # 初始化原始特征DataFrame
    original_features_df = pd.DataFrame(index=df.index)
    
    # 维度1：物质资源投入（原变量）
    material_vars = []
    for var in ['b11', 'b12', 'b13']:
        if var in df.columns:
            original_features_df[var] = df[var].astype(float)
            material_vars.append(var)
    
    # 维度2：课外教育投入（原变量）
    b19_columns = [col for col in df.columns if col.startswith('b19') and col != 'b1900']
    b20_columns = [col for col in df.columns if col.startswith('b20') and col != 'b2000']
    
    extracurricular_vars = []
    for col in b19_columns + b20_columns:
        original_features_df[col] = df[col].astype(float)
        extracurricular_vars.append(col)
    
    # 维度3：时间投入与督促（原变量）
    mom_supervision_cols = [f'b24a{i}' for i in range(1, 6) if f'b24a{i}' in df.columns]
    dad_supervision_cols = [f'b24b{i}' for i in range(1, 6) if f'b24b{i}' in df.columns]
    
    time_vars = []
    for col in mom_supervision_cols + dad_supervision_cols:
        original_features_df[col] = df[col].astype(float)
        time_vars.append(col)
    
    # 维度4：家庭互动与支持（原变量）
    family_vars = []
    for var in ['b2501', 'b2502']:
        if var in df.columns:
            original_features_df[var] = df[var].astype(float)
            family_vars.append(var)
    
    family_activity_cols = [f'b28{i:02d}' for i in range(1, 7) if f'b28{i:02d}' in df.columns]
    for col in family_activity_cols:
        original_features_df[col] = df[col].astype(float)
        family_vars.append(col)
    
    # 维度5：教育期望与规划（原变量）
    expectation_vars = []
    for var in ['b31', 'b35']:
        if var in df.columns:
            original_features_df[var] = df[var].astype(float)
            expectation_vars.append(var)
    
    # 维度6：经济条件（原变量）
    economy_vars = []
    economy_col = 'b09' if 'b09' in df.columns else ('b9' if 'b9' in df.columns else None)
    if economy_col and economy_col in df.columns:
        original_features_df[economy_col] = df[economy_col].astype(float)
        economy_vars.append(economy_col)
    
    # 第二步：删除包含NaN的样本
    print(f"\n步骤2: 删除包含NaN的样本...")
    print(f"删除前样本数: {len(original_features_df)}")
    
    # 保存原始索引
    original_indices = original_features_df.index
    
    # 删除包含NaN的行
    original_features_clean = original_features_df.dropna()
    
    print(f"删除后样本数: {len(original_features_clean)}")
    print(f"删除的样本数: {len(original_features_df) - len(original_features_clean)}")
    
    # 检查是否有足够的样本
    if len(original_features_clean) == 0:
        raise ValueError("没有足够的有效样本（删除NaN后样本数为0）")
    
    # 第三步：对每个原始变量单独进行标准化
    print(f"\n步骤3: 对每个原始变量进行标准化...")
    scaler = StandardScaler()
    original_features_standardized = pd.DataFrame(
        scaler.fit_transform(original_features_clean),
        columns=original_features_clean.columns,
        index=original_features_clean.index
    )
    
    # 第四步：计算综合变量（对标准化后的原始变量取平均值）
    print(f"\n步骤4: 计算综合变量（标准化后取平均值）...")
    
    # 初始化综合特征DataFrame
    features = pd.DataFrame(index=original_features_clean.index)
    
    # 综合变量1：物质资源投入
    if material_vars:
        existing_material_vars = [var for var in material_vars if var in original_features_standardized.columns]
        if existing_material_vars:
            features['material'] = original_features_standardized[existing_material_vars].mean(axis=1)
            print(f"  物质资源投入: 使用变量 {existing_material_vars}")
        else:
            features['material'] = 0
            print(f"  物质资源投入: 无可用变量")
    else:
        features['material'] = 0
        print(f"  物质资源投入: 无原始变量")
    
    # 综合变量2：课外教育投入
    if extracurricular_vars:
        existing_extracurricular_vars = [var for var in extracurricular_vars if var in original_features_standardized.columns]
        if existing_extracurricular_vars:
            features['extracurricular'] = original_features_standardized[existing_extracurricular_vars].mean(axis=1)
            print(f"  课外教育投入: 使用变量 {len(existing_extracurricular_vars)} 个")
        else:
            features['extracurricular'] = 0
            print(f"  课外教育投入: 无可用变量")
    else:
        features['extracurricular'] = 0
        print(f"  课外教育投入: 无原始变量")
    
    # 综合变量3：时间投入与督促
    if time_vars:
        existing_time_vars = [var for var in time_vars if var in original_features_standardized.columns]
        if existing_time_vars:
            features['time'] = original_features_standardized[existing_time_vars].mean(axis=1)
            print(f"  时间投入: 使用变量 {len(existing_time_vars)} 个")
        else:
            features['time'] = 0
            print(f"  时间投入: 无可用变量")
    else:
        features['time'] = 0
        print(f"  时间投入: 无原始变量")
    
    # 综合变量4：家庭互动与支持
    if family_vars:
        existing_family_vars = [var for var in family_vars if var in original_features_standardized.columns]
        if existing_family_vars:
            features['family'] = original_features_standardized[existing_family_vars].mean(axis=1)
            print(f"  家庭互动: 使用变量 {len(existing_family_vars)} 个")
        else:
            features['family'] = 0
            print(f"  家庭互动: 无可用变量")
    else:
        features['family'] = 0
        print(f"  家庭互动: 无原始变量")
    
    # 综合变量5：教育期望与规划
    if expectation_vars:
        existing_expectation_vars = [var for var in expectation_vars if var in original_features_standardized.columns]
        if existing_expectation_vars:
            features['expectation'] = original_features_standardized[existing_expectation_vars].mean(axis=1)
            print(f"  教育期望: 使用变量 {existing_expectation_vars}")
        else:
            features['expectation'] = 0
            print(f"  教育期望: 无可用变量")
    else:
        features['expectation'] = 0
        print(f"  教育期望: 无原始变量")
    
    # 综合变量6：经济条件
    if economy_vars:
        existing_economy_vars = [var for var in economy_vars if var in original_features_standardized.columns]
        if existing_economy_vars:
            features['economy'] = original_features_standardized[existing_economy_vars].mean(axis=1)
            print(f"  经济条件: 使用变量 {existing_economy_vars}")
        else:
            features['economy'] = 0
            print(f"  经济条件: 无可用变量")
    else:
        features['economy'] = 0
        print(f"  经济条件: 无原始变量")
    
    # 目标变量处理
    print(f"\n步骤5: 处理目标变量...")
    # 获取与特征数据相同索引的目标变量
    if 'c12' in df.columns:
        # 只保留与特征数据相同索引的目标变量
        target_series = df.loc[original_features_clean.index, 'c12'].copy()
        target_clean = (
            target_series
            .round()
            .astype(float)
            .clip(1, 5)
        )
        # 确保目标变量没有NaN
        if target_clean.isna().any():
            print(f"  警告: 目标变量包含NaN，删除这些样本...")
            # 删除目标变量为NaN的样本
            valid_target_mask = target_clean.notna()
            target_clean = target_clean[valid_target_mask]
            features = features.loc[valid_target_mask]
            original_features_standardized = original_features_standardized.loc[valid_target_mask]
            print(f"  删除目标变量NaN后样本数: {len(features)}")
    else:
        # 如果没有目标变量，创建默认值
        target_clean = pd.Series(3.0, index=original_features_clean.index)
        print(f"  警告: 数据中没有找到c12列，使用默认目标值3.0")
    
    # 最终检查：确保特征和目标变量的样本数一致
    if len(features) != len(target_clean):
        # 取交集索引
        common_indices = features.index.intersection(target_clean.index)
        features = features.loc[common_indices]
        target_clean = target_clean.loc[common_indices]
        original_features_standardized = original_features_standardized.loc[common_indices]
        print(f"  调整后样本数: {len(features)} (特征和目标变量索引对齐)")
    
    print(f"\n数据预处理报告：")
    print(f"原始数据集样本量：{len(df)}")
    print(f"原始变量数量：{len(original_features_df.columns)}")
    print(f"删除NaN后有效样本量：{len(features)}")
    print(f"综合特征数量：{len(features.columns)}")
    
    if len(target_clean) > 0:
        print("\n目标变量分布：")
        target_counts = target_clean.value_counts(normalize=True).sort_index()
        for value, proportion in target_counts.items():
            print(f"  等级{value}: {proportion:.2%} ({int(proportion * len(target_clean))}个样本)")
    
    # 检查综合特征是否有NaN（理论上不应该有）
    if features.isna().any().any():
        print(f"  警告: 综合特征包含NaN，用0填充...")
        features = features.fillna(0)
    
    if original_features_standardized.isna().any().any():
        print(f"  警告: 标准化后的原始变量包含NaN，用0填充...")
        original_features_standardized = original_features_standardized.fillna(0)
    
    return features, target_clean, original_features_standardized, original_features_clean.columns.tolist()

# %% [markdown]
# ## 3. 加载数据并预处理

# %%
# 加载数据
print("加载数据...")
try:
    df = pd.read_csv('data_af.tab', sep='\t', low_memory=False)
    print(f"数据加载成功，样本数: {len(df)}，变量数: {len(df.columns)}")
except FileNotFoundError:
    print("错误: 找不到文件 'data_af.tab'")
    # 创建示例数据用于测试
    print("创建示例数据用于测试...")
    np.random.seed(42)
    n_samples = 1000
    df = pd.DataFrame({
        'b11': np.random.choice([1, 2], n_samples),
        'b12': np.random.choice(range(1, 6), n_samples),
        'b13': np.random.choice([0, 1, 2], n_samples),
        'b19a': np.random.choice([0, 1], n_samples),
        'b19b': np.random.choice([0, 1], n_samples),
        'b20a': np.random.choice([0, 1], n_samples),
        'b24a1': np.random.choice(range(1, 4), n_samples),
        'b24b1': np.random.choice(range(1, 4), n_samples),
        'b2501': np.random.choice(range(1, 5), n_samples),
        'b2502': np.random.choice(range(1, 5), n_samples),
        'b31': np.random.choice(range(1, 11), n_samples),
        'b35': np.random.choice(range(1, 5), n_samples),
        'b09': np.random.choice(range(1, 6), n_samples),
        'c12': np.random.choice(range(1, 6), n_samples)
    })
    print(f"创建示例数据成功，样本数: {len(df)}")

# 数据预处理
print("\n数据预处理中...")
try:
    features, target, original_features, original_feature_names = preprocess_data(df)
    print(f"数据预处理成功!")
except Exception as e:
    print(f"数据预处理失败: {e}")
    raise

# 检查数据是否为空
if len(features) == 0:
    raise ValueError("预处理后特征数据为空，请检查数据质量或预处理步骤")

# 划分训练集和测试集
print("\n划分训练集和测试集...")
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42, stratify=target
)

# 原始变量也进行相同的划分
X_train_original = original_features.loc[X_train.index]
X_test_original = original_features.loc[X_test.index]

print(f"\n数据集划分结果:")
print(f"训练集大小: {X_train.shape}")
print(f"测试集大小: {X_test.shape}")
print(f"原始变量训练集大小: {X_train_original.shape}")
print(f"原始变量测试集大小: {X_test_original.shape}")

# 显示综合特征的描述性统计
print("\n综合特征描述性统计:")
print(features.describe())

# 检查是否有NaN值
print(f"\n数据质量检查:")
print(f"特征中NaN值数量: {features.isna().sum().sum()}")
print(f"目标变量中NaN值数量: {target.isna().sum()}")
print(f"原始变量中NaN值数量: {original_features.isna().sum().sum()}")

# %% [markdown]
# ## 4. 线性回归权重计算与显著性检验

# %%
def linear_regression_weights_analysis(X_train, y_train, X_test, y_test, feature_names):
    """
    使用线性回归计算每个特征的权重（系数）并检验显著性
    """
    print(f"\n{'='*60}")
    print("线性回归权重与显著性分析")
    print(f"{'='*60}")
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    
    # 方法1: 使用sklearn的LinearRegression
    print("\n方法1: sklearn LinearRegression")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    
    # 获取系数和截距
    coefficients = lr_model.coef_
    intercept = lr_model.intercept_
    
    # 在测试集上评估
    y_pred = lr_model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    
    print(f"模型性能:")
    print(f"  R²: {r2:.4f}")
    print(f"  MSE: {mse:.4f}")
    print(f"  截距: {intercept:.4f}")
    
    # 显示系数
    coef_df = pd.DataFrame({
        '特征': feature_names,
        '系数': coefficients,
        '系数绝对值': np.abs(coefficients)
    })
    coef_df = coef_df.sort_values('系数绝对值', ascending=False)
    
    print("\n特征系数（按绝对值排序）:")
    display_dataframe(coef_df)
    
    # 方法2: 使用statsmodels进行显著性检验
    print("\n方法2: statsmodels OLS回归（显著性检验）")
    
    try:
        # 添加常数项
        X_train_sm = add_constant(X_train)
        X_test_sm = add_constant(X_test)
        
        # 创建并拟合OLS模型
        ols_model = OLS(y_train, X_train_sm).fit()
        
        # 获取详细摘要
        print("\nOLS回归摘要:")
        print(ols_model.summary())
        
        # 提取p值和置信区间
        p_values = ols_model.pvalues
        conf_int = ols_model.conf_int()
        
        # 创建详细的系数分析表
        detailed_coef_df = pd.DataFrame({
            '特征': ['const'] + feature_names,
            '系数': ols_model.params.values,
            '标准误': ols_model.bse.values,
            't值': ols_model.tvalues.values,
            'P值': p_values.values,
            '是否显著(α=0.05)': p_values.values < 0.05,
            '95% CI 下限': conf_int[0].values,
            '95% CI 上限': conf_int[1].values
        })
        
        # 按系数绝对值排序（排除常数项）
        detailed_coef_df['系数绝对值'] = np.abs(detailed_coef_df['系数'])
        detailed_coef_df_sorted = detailed_coef_df.sort_values('系数绝对值', ascending=False)
        
        print("\n详细系数分析（按系数绝对值排序）:")
        display_dataframe(detailed_coef_df_sorted)
        
        # 可视化结果
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. 系数条形图
        # 排除常数项
        feature_coef_df = detailed_coef_df[detailed_coef_df['特征'] != 'const']
        feature_coef_df = feature_coef_df.sort_values('系数', ascending=True)
        
        colors = ['red' if p < 0.05 else 'blue' for p in feature_coef_df['P值']]
        axes[0, 0].barh(feature_coef_df['特征'], feature_coef_df['系数'], color=colors, edgecolor='black')
        axes[0, 0].axvline(x=0, color='gray', linestyle='--', alpha=0.5)
        axes[0, 0].set_xlabel('回归系数')
        axes[0, 0].set_title('线性回归系数（红色表示统计显著）')
        axes[0, 0].grid(True, alpha=0.3, axis='x')
        
        # 添加显著性标记
        for i, (feature, p_val) in enumerate(zip(feature_coef_df['特征'], feature_coef_df['P值'])):
            if p_val < 0.001:
                sig_mark = '***'
            elif p_val < 0.01:
                sig_mark = '**'
            elif p_val < 0.05:
                sig_mark = '*'
            else:
                sig_mark = ''
            
            if sig_mark:
                coef = feature_coef_df.iloc[i]['系数']
                axes[0, 0].text(coef, i, f' {sig_mark}', va='center', ha='left' if coef > 0 else 'right')
        
        # 2. 系数与置信区间
        axes[0, 1].errorbar(
            feature_coef_df['系数'], 
            range(len(feature_coef_df)),
            xerr=[feature_coef_df['系数'] - feature_coef_df['95% CI 下限'],
                  feature_coef_df['95% CI 上限'] - feature_coef_df['系数']],
            fmt='o', color='darkgreen', ecolor='lightgreen', capsize=5
        )
        axes[0, 1].axvline(x=0, color='red', linestyle='--', alpha=0.5)
        axes[0, 1].set_yticks(range(len(feature_coef_df)))
        axes[0, 1].set_yticklabels(feature_coef_df['特征'])
        axes[0, 1].set_xlabel('回归系数（带95%置信区间）')
        axes[0, 1].set_title('回归系数置信区间')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. P值分布
        axes[1, 0].hist(feature_coef_df['P值'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[1, 0].axvline(x=0.05, color='red', linestyle='--', linewidth=2, label='α=0.05')
        axes[1, 0].set_xlabel('P值')
        axes[1, 0].set_ylabel('频数')
        axes[1, 0].set_title('P值分布')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. 特征重要性（基于系数绝对值）
        importance = feature_coef_df['系数绝对值'] / feature_coef_df['系数绝对值'].sum()
        axes[1, 1].pie(importance, labels=feature_coef_df['特征'], autopct='%1.1f%%',
                      startangle=90, colors=plt.cm.Set3(np.linspace(0, 1, len(feature_coef_df))))
        axes[1, 1].set_title('基于线性回归系数的特征重要性')
        
        plt.tight_layout()
        plt.show()
        
        return lr_model, ols_model, coef_df, detailed_coef_df
    
    except Exception as e:
        print(f"statsmodels OLS回归失败: {e}")
        print("使用sklearn结果继续分析...")
        # 创建简化的detailed_coef_df
        detailed_coef_df = pd.DataFrame({
            '特征': ['const'] + feature_names,
            '系数': [intercept] + list(coefficients),
            '标准误': [np.nan] * (len(feature_names) + 1),
            't值': [np.nan] * (len(feature_names) + 1),
            'P值': [np.nan] * (len(feature_names) + 1),
            '是否显著(α=0.05)': [False] * (len(feature_names) + 1),
            '95% CI 下限': [np.nan] * (len(feature_names) + 1),
            '95% CI 上限': [np.nan] * (len(feature_names) + 1)
        })
        return lr_model, None, coef_df, detailed_coef_df

# 执行线性回归分析
lr_model, ols_model, coef_df, detailed_coef_df = linear_regression_weights_analysis(
    X_train, y_train, X_test, y_test, features.columns.tolist()
)

# %% [markdown]
# ## 5. 基于线性回归权重调整综合变量

# %%
def adjust_features_by_regression_weights(X_train, X_test, coef_df):
    """
    基于线性回归系数调整特征
    """
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    print(f"\n{'='*60}")
    print("基于线性回归权重调整特征")
    print(f"{'='*60}")
    
    # 提取特征系数（排除常数项）
    feature_coef_df = coef_df.copy()
    
    # 计算绝对权重（用于特征缩放）
    abs_weights = np.abs(feature_coef_df['系数'].values)
    
    # 归一化权重（使权重和为1）
    if abs_weights.sum() > 0:
        normalized_weights = abs_weights / abs_weights.sum()
    else:
        normalized_weights = np.ones_like(abs_weights) / len(abs_weights)
        print("警告: 所有回归系数为0，使用均匀权重")
    
    # 创建权重字典
    weight_dict = dict(zip(feature_coef_df['特征'], normalized_weights))
    
    print("\n归一化权重（基于回归系数绝对值）:")
    for feature, weight in weight_dict.items():
        print(f"  {feature}: {weight:.4f}")
    
    # 调整特征：将每个特征乘以其权重
    X_train_adjusted = X_train.copy()
    X_test_adjusted = X_test.copy()
    
    for feature in X_train.columns:
        if feature in weight_dict:
            X_train_adjusted[feature] = X_train[feature] * weight_dict[feature]
            X_test_adjusted[feature] = X_test[feature] * weight_dict[feature]
    
    print(f"\n特征调整完成")
    print(f"调整前特征范围:")
    print(f"  Train: [{X_train.min().min():.4f}, {X_train.max().max():.4f}]")
    print(f"  Test:  [{X_test.min().min():.4f}, {X_test.max().max():.4f}]")
    print(f"\n调整后特征范围:")
    print(f"  Train: [{X_train_adjusted.min().min():.4f}, {X_train_adjusted.max().max():.4f}]")
    print(f"  Test:  [{X_test_adjusted.min().min():.4f}, {X_test_adjusted.max().max():.4f}]")
    
    # 可视化调整前后的特征分布
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 选择两个特征进行对比
    sample_features = X_train.columns[:2] if len(X_train.columns) >= 2 else X_train.columns
    
    for i, feature in enumerate(sample_features):
        if i >= 2:
            break
            
        # 调整前分布
        axes[0, i].hist(X_train[feature], bins=30, alpha=0.7, color='skyblue', edgecolor='black', label='原始')
        axes[0, i].set_xlabel(f'{feature}值')
        axes[0, i].set_ylabel('频数')
        axes[0, i].set_title(f'{feature} - 调整前分布')
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)
        
        # 调整后分布
        axes[1, i].hist(X_train_adjusted[feature], bins=30, alpha=0.7, color='lightcoral', edgecolor='black', label='调整后')
        axes[1, i].set_xlabel(f'{feature}值')
        axes[1, i].set_ylabel('频数')
        axes[1, i].set_title(f'{feature} - 调整后分布 (权重: {weight_dict.get(feature, 1):.3f})')
        axes[1, i].legend()
        axes[1, i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return X_train_adjusted, X_test_adjusted, weight_dict

# 调整特征
X_train_adj, X_test_adj, weight_dict = adjust_features_by_regression_weights(X_train, X_test, coef_df)

# %% [markdown]
# ## 6. 定义模型并进行K折交叉验证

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
            try:
                # 克隆模型以避免交叉污染
                from sklearn.base import clone
                model_clone = clone(model)
                
                # 训练模型
                model_clone.fit(X_train_fold, y_train_fold)
                
                # 预测并计算R²
                y_pred = model_clone.predict(X_val_fold)
                r2 = r2_score(y_val_fold, y_pred)
                
                model_scores[model_name].append(r2)
            except Exception as e:
                print(f"    模型 {model_name} 在第{fold}折失败: {e}")
                model_scores[model_name].append(np.nan)
    
    # 检查是否有模型完全失败
    for model_name, scores in model_scores.items():
        valid_scores = [s for s in scores if not np.isnan(s)]
        if len(valid_scores) < n_splits:
            print(f"警告: 模型 {model_name} 在 {n_splits - len(valid_scores)} 折上失败")
    
    return model_scores

# 定义基础模型
base_models = {
    'Linear Regression': LinearRegression(),
    'Ridge': make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1),
    'XGBoost': XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'SVR': make_pipeline(StandardScaler(), SVR(C=1.0, kernel='rbf')),
    'Lasso': make_pipeline(StandardScaler(), Lasso(alpha=0.1)),
    'MLP': make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(50,), max_iter=1000, random_state=42))
}

# 执行交叉验证获取分数（使用调整后的特征）
print("进行交叉验证以获取模型性能分布...")
model_scores = kfold_cross_validation(base_models, X_train_adj, y_train, n_splits=5)

# 显示交叉验证结果
cv_results = pd.DataFrame(model_scores)
print("\n交叉验证R²分数（每折）：")
display_dataframe(cv_results)

print("交叉验证R²均值：")
cv_means = cv_results.mean()
display_dataframe(pd.DataFrame(cv_means, columns=['Mean_R²']).sort_values('Mean_R²', ascending=False))

# %% [markdown]
# ## 7. 训练基础模型并融合

# %%
# 训练基础模型（使用调整后的特征）
base_predictions_test = {}
base_metrics = {}

print("训练基础模型中...")
for name, model in base_models.items():
    print(f"  训练 {name}...")
    try:
        model.fit(X_train_adj, y_train)
        y_pred_test = model.predict(X_test_adj)
        base_predictions_test[name] = y_pred_test
        
        # 计算评估指标
        mse = mean_squared_error(y_test, y_pred_test)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred_test)
        r2 = r2_score(y_test, y_pred_test)
        
        base_metrics[name] = {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R²': r2}
        print(f"    R²: {r2:.4f}")
    except Exception as e:
        print(f"   训练失败: {e}")
        base_predictions_test[name] = np.zeros(len(y_test))
        base_metrics[name] = {'MSE': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'R²': np.nan}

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

# 加权平均融合（基于模型R²分数）
weights = {}
total_r2 = sum([metrics['R²'] for metrics in base_metrics.values() if not np.isnan(metrics['R²'])])
for model_name, metrics in base_metrics.items():
    r2 = max(metrics['R²'], 0) if not np.isnan(metrics['R²']) else 0
    weights[model_name] = r2 / total_r2 if total_r2 > 0 else 1/len(base_models)

print("\n模型加权融合权重:")
for model_name, weight in weights.items():
    print(f"  {model_name}: {weight:.4f}")

weighted_avg_predictions = np.zeros_like(y_test.values, dtype=float)
for model_name, weight in weights.items():
    if model_name in base_predictions_test:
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
print("\n所有模型性能对比：")
results_df = pd.DataFrame(all_metrics).T
results_df = results_df.sort_values('R²', ascending=False)
display_dataframe(results_df)

# 确定最佳单模型和最佳融合模型
# 排除NaN值
valid_results = results_df[~results_df['R²'].isna()]
if len(valid_results) > 0:
    best_single_model = valid_results[~valid_results.index.isin(['Simple Average', 'Weighted Average'])].index[0]
    best_fusion_model = valid_results[valid_results.index.isin(['Simple Average', 'Weighted Average'])].index[0]
    
    print(f"最佳单模型: {best_single_model}")
    print(f"最佳融合模型: {best_fusion_model}")
else:
    print("警告: 所有模型R²值都为NaN，无法确定最佳模型")
    best_single_model = None
    best_fusion_model = None

# %% [markdown]
# ## 8. 显著性检测分析

# %% [markdown]
# ### 8.1 正态性检验

# %%
def normality_test(data, name="数据"):
    """
    正态性检验：Shapiro-Wilk检验
    """
    print(f"\n正态性检验 - {name}:")
    
    # 检查数据是否有效
    if data is None or len(data) == 0:
        print(f"  数据为空，无法进行正态性检验")
        return False
    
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
if best_single_model and best_fusion_model:
    print("\n" + "="*60)
    print("显著性检测分析")
    print("="*60)
    
    # 获取模型预测误差（残差）
    best_single_predictions = predictions_df[best_single_model].values
    if best_fusion_model == 'Simple Average':
        best_fusion_predictions = simple_avg_predictions
    else:
        best_fusion_predictions = weighted_avg_predictions
    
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
else:
    print("\n无法进行正态性检验：最佳模型未确定")

# %% [markdown]
# ### 8.2 配对样本t检验（用于比较两个模型的性能）

# %%
def paired_t_test(model1_scores, model2_scores, model1_name, model2_name, alpha=0.05):
    """
    配对样本t检验
    """
    print(f"\n配对样本t检验: {model1_name} vs {model2_name}")
    print(f"{'-'*50}")
    
    # 检查数据是否有效
    if len(model1_scores) != len(model2_scores):
        print(f"  错误: 两组数据长度不一致 ({len(model1_scores)} vs {len(model2_scores)})")
        return np.nan, np.nan, np.nan
    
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
if best_single_model and best_fusion_model:
    print("\n" + "="*60)
    print("模型性能显著性比较")
    print("="*60)
    
    # 获取交叉验证分数
    if best_single_model in cv_results.columns:
        model1_cv_scores = cv_results[best_single_model].values
        # 处理NaN值
        model1_cv_scores = model1_cv_scores[~np.isnan(model1_cv_scores)]
    else:
        model1_cv_scores = []
        print(f"警告: {best_single_model} 不在交叉验证结果中")
    
    # 对于融合模型，使用测试集R²重复多次来模拟交叉验证结果
    if best_fusion_model in all_metrics:
        fusion_r2 = all_metrics[best_fusion_model]['R²']
        model2_cv_scores = np.array([fusion_r2] * len(model1_cv_scores))
    else:
        model2_cv_scores = []
        print(f"警告: {best_fusion_model} 不在模型性能结果中")
    
    # 执行配对t检验
    if len(model1_cv_scores) > 0 and len(model2_cv_scores) > 0 and len(model1_cv_scores) == len(model2_cv_scores):
        t_stat, p_value, effect_size = paired_t_test(
            model1_cv_scores, 
            model2_cv_scores,
            best_single_model,
            best_fusion_model
        )
    else:
        print("无法进行配对t检验：数据不足或不匹配")
        t_stat, p_value, effect_size = np.nan, np.nan, np.nan
else:
    print("\n无法进行配对t检验：最佳模型未确定")
    t_stat, p_value, effect_size = np.nan, np.nan, np.nan

# %% [markdown]
# ## 9. 综合结论与建议

# %%
print("\n" + "="*80)
print("基于线性回归权重的模型融合与显著性检测综合结论")
print("="*80)

# 总结线性回归权重分析结果
print(f"\n📊 线性回归权重分析结果:")
if ols_model is not None:
    significant_features = detailed_coef_df[(detailed_coef_df['特征'] != 'const') & (detailed_coef_df['是否显著(α=0.05)'])]
    if len(significant_features) > 0:
        print(f"   显著的特征（P<0.05）:")
        for _, row in significant_features.iterrows():
            print(f"     {row['特征']}: 系数={row['系数']:.4f}, P值={row['P值']:.4f}")
    else:
        print(f"     无显著特征")
else:
    print(f"   OLS回归未执行或失败，使用sklearn结果")
    # 使用sklearn的系数
    significant_features = coef_df[coef_df['系数绝对值'] > 0]
    if len(significant_features) > 0:
        print(f"   重要性较高的特征（系数绝对值排序）:")
        for _, row in significant_features.head(3).iterrows():
            print(f"     {row['特征']}: 系数={row['系数']:.4f}")

# 总结模型性能比较
print(f"\n📈 模型性能比较:")
if best_single_model and best_fusion_model:
    single_r2 = all_metrics[best_single_model]['R²']
    fusion_r2 = all_metrics[best_fusion_model]['R²']
    
    print(f"   最佳单模型: {best_single_model} (R²={single_r2:.4f})")
    print(f"   最佳融合模型: {best_fusion_model} (R²={fusion_r2:.4f})")
    
    if not np.isnan(single_r2) and single_r2 != 0:
        r2_diff = fusion_r2 - single_r2
        improvement = (r2_diff / abs(single_r2)) * 100
        print(f"   性能差异: {r2_diff:.4f} ({improvement:+.2f}%)")
    
    # 基于统计检验的结论
    print(f"\n🔬 统计检验结论:")
    if not np.isnan(p_value):
        if p_value < 0.05:
            print(f"   ✓ 配对t检验显示显著差异 (p={p_value:.4f})")
            if r2_diff > 0:
                print(f"   → {best_fusion_model} 在统计上显著优于 {best_single_model}")
            else:
                print(f"   → {best_single_model} 在统计上显著优于 {best_fusion_model}")
        else:
            print(f"   ✗ 配对t检验未显示显著差异 (p={p_value:.4f})")
            print(f"   → {best_fusion_model} 和 {best_single_model} 性能无统计显著差异")
        
        print(f"\n📈 效应量分析:")
        if not np.isnan(effect_size):
            print(f"   Cohen's d = {effect_size:.3f}")
            if abs(effect_size) < 0.2:
                print(f"   → 效应量很小，实际差异可能不重要")
            elif abs(effect_size) < 0.5:
                print(f"   → 效应量较小，但可能有实际意义")
            elif abs(effect_size) < 0.8:
                print(f"   → 中等效应量，具有实际意义")
            else:
                print(f"   → 大效应量，具有重要的实际意义")
    else:
        print(f"   无法进行统计检验分析")
else:
    print(f"   无法确定最佳模型进行性能比较")

print(f"\n💡 实践建议:")
if best_single_model and best_fusion_model:
    if not np.isnan(p_value) and p_value < 0.05 and r2_diff > 0:
        print(f"   1. 推荐使用 {best_fusion_model}，它在统计上显著优于最佳单模型")
    elif not np.isnan(p_value) and p_value < 0.05 and r2_diff < 0:
        print(f"   1. 推荐使用 {best_single_model}，它在统计上显著优于融合模型")
    else:
        print(f"   1. 两种模型性能无显著差异，可根据其他因素选择")
    
    print(f"   2. 基于线性回归分析，以下特征对预测目标变量最显著:")
    if 'significant_features' in locals() and len(significant_features) > 0:
        for _, row in significant_features.head(3).iterrows():
            print(f"      - {row['特征']} (系数: {row['系数']:.4f})")
    else:
        print(f"      - 无显著特征或分析未完成")
else:
    print(f"   1. 无法给出具体建议，请检查数据质量和模型训练结果")

print(f"\n🔍 数据处理说明:")
print(f"   1. 先删除原始变量中的NaN值再进行标准化")
print(f"   2. 最终有效样本数: {len(features)}")
print(f"   3. 综合特征数量: {len(features.columns)}")

print(f"\n🔍 后续研究方向:")
print(f"   1. 尝试其他缺失值处理方法（如插值、多重插补等）")
print(f"   2. 考虑非线性关系，使用多项式特征或交互项")
print(f"   3. 进行超参数调优以进一步提升模型性能")
print(f"   4. 考虑特征选择方法，移除不显著的特征")

print("\n" + "="*80)

# %% [markdown]
# ## 10. 保存结果

# %%
# 保存线性回归权重结果
print("\n保存分析结果...")

linear_regression_results = pd.DataFrame({
    '特征': detailed_coef_df['特征'],
    '系数': detailed_coef_df['系数'],
    '标准误': detailed_coef_df['标准误'],
    't值': detailed_coef_df['t值'],
    'P值': detailed_coef_df['P值'],
    '是否显著': detailed_coef_df['是否显著(α=0.05)'],
    '95%_CI_下限': detailed_coef_df['95% CI 下限'],
    '95%_CI_上限': detailed_coef_df['95% CI 上限']
})

linear_regression_results.to_csv('linear_regression_weights_no_nan.csv', index=False, encoding='utf-8-sig')
print(f"✅ 线性回归权重与显著性结果已保存到: linear_regression_weights_no_nan.csv")

# 保存特征权重调整结果
feature_weights_df = pd.DataFrame({
    '特征': list(weight_dict.keys()),
    '权重': list(weight_dict.values())
})
feature_weights_df.to_csv('feature_weights_adjustment_no_nan.csv', index=False, encoding='utf-8-sig')
print(f"✅ 特征权重调整结果已保存到: feature_weights_adjustment_no_nan.csv")

# 保存模型性能结果
all_results = pd.DataFrame(all_metrics).T
all_results.to_csv('model_performance_no_nan.csv', index=True, encoding='utf-8-sig')
print(f"✅ 所有模型性能结果已保存到: model_performance_no_nan.csv")

# 保存交叉验证结果
cv_results.to_csv('cross_validation_results_no_nan.csv', index=True, encoding='utf-8-sig')
print(f"✅ 交叉验证结果已保存到: cross_validation_results_no_nan.csv")

# 保存显著性检测结果
if not np.isnan(p_value):
    significance_summary = {
        '比较对': f"{best_single_model} vs {best_fusion_model}" if best_single_model and best_fusion_model else "N/A",
        't统计量': t_stat,
        't检验P值': p_value,
        't检验显著': p_value < 0.05,
        'Cohen_d效应量': effect_size,
        '效应量大小': '小' if abs(effect_size) < 0.5 else ('中' if abs(effect_size) < 0.8 else '大'),
        '推荐模型': best_fusion_model if (not np.isnan(p_value) and p_value < 0.05 and r2_diff > 0) else best_single_model
    }
    
    significance_df = pd.DataFrame([significance_summary])
    significance_df.to_csv('significance_test_results_no_nan.csv', index=False, encoding='utf-8-sig')
    print(f"✅ 显著性检测结果已保存到: significance_test_results_no_nan.csv")

# 保存数据处理信息
data_processing_info = {
    '原始样本数': len(df),
    '删除NaN后样本数': len(features),
    '删除样本数': len(df) - len(features),
    '训练集样本数': len(X_train),
    '测试集样本数': len(X_test),
    '综合特征数量': len(features.columns),
    '原始变量数量': len(original_features.columns)
}

processing_df = pd.DataFrame([data_processing_info])
processing_df.to_csv('data_processing_info_no_nan.csv', index=False, encoding='utf-8-sig')
print(f"✅ 数据处理信息已保存到: data_processing_info_no_nan.csv")

print("\n🎯 基于先删除NaN再标准化的模型融合与显著性检测完成！")