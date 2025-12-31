# %% [markdown]
# # 路径分析（整合线性回归数据处理版本）
# 本代码整合了线性回归数据处理逻辑，并在此基础上进行路径分析

# %% [markdown]
# ## 1. 导入库

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

# %% [markdown]
# ## 2. 整合的数据预处理函数（先删除NaN再标准化）

# %%
def preprocess_data_for_path(df):
    """
    整合的数据预处理函数（基于线性回归代码修改）
    步骤：
    1. 收集所有原始变量
    2. 删除包含NaN的样本
    3. 对每个原始变量单独进行标准化
    4. 计算每个综合变量：对包含的标准化原始变量取平均值
    
    返回：
    - features_clean: 综合特征（6个维度）
    - original_features_standardized: 标准化后的原始变量
    - original_features_names: 原始变量名称
    """
    print("开始数据预处理（路径分析版本）...")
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
    
    # 检查综合特征是否有NaN（理论上不应该有）
    if features.isna().any().any():
        print(f"  警告: 综合特征包含NaN，用0填充...")
        features = features.fillna(0)
    
    if original_features_standardized.isna().any().any():
        print(f"  警告: 标准化后的原始变量包含NaN，用0填充...")
        original_features_standardized = original_features_standardized.fillna(0)
    
    print(f"\n数据预处理完成！")
    print(f"原始数据集样本量：{len(df)}")
    print(f"删除NaN后有效样本量：{len(features)}")
    print(f"综合特征数量：{len(features.columns)}")
    
    return features, original_features_standardized, original_features_clean.columns.tolist()

# %% [markdown]
# ## 3. 路径分析函数

# %%
def path_analysis_with_processed_data(features, outcome_var, mediation_vars=None):
    """
    使用预处理后的数据进行路径分析
    
    参数：
    - features: 预处理后的综合特征DataFrame
    - outcome_var: 结果变量名称（字符串）
    - mediation_vars: 中介变量列表，如果为None则进行直接效应分析
    
    返回：
    - 路径分析结果字典，包含直接效应、间接效应等信息
    """
    print(f"\n{'='*60}")
    print("路径分析开始")
    print(f"{'='*60}")
    
    # 确保结果变量在特征中
    if outcome_var not in features.columns:
        raise ValueError(f"结果变量 '{outcome_var}' 不在特征数据中")
    
    # 准备结果变量和预测变量
    y = features[outcome_var]
    X = features.drop(columns=[outcome_var])
    
    # 如果有中介变量，调整预测变量
    if mediation_vars:
        # 确保所有中介变量都在特征中
        for med_var in mediation_vars:
            if med_var not in features.columns:
                raise ValueError(f"中介变量 '{med_var}' 不在特征数据中")
        
        # 将中介变量从预测变量中移除（它们将作为中介处理）
        X = X.drop(columns=mediation_vars)
    
    # 添加常数项
    X_with_const = add_constant(X)
    
    # 拟合OLS模型（直接效应）
    print(f"\n1. 直接效应分析：{outcome_var} ~ {', '.join(X.columns)}")
    direct_model = OLS(y, X_with_const).fit()
    
    print("直接效应模型摘要：")
    print(direct_model.summary())
    
    # 如果有中介变量，进行中介效应分析
    indirect_results = {}
    if mediation_vars:
        print(f"\n2. 中介效应分析")
        
        for med_var in mediation_vars:
            print(f"\n  分析中介变量: {med_var}")
            
            # 第一步：预测变量对中介变量的回归
            print(f"   第一步: {med_var} ~ {', '.join(X.columns)}")
            X_med = add_constant(X)
            med_model = OLS(features[med_var], X_med).fit()
            
            # 第二步：预测变量和中介变量对结果变量的回归
            print(f"   第二步: {outcome_var} ~ {', '.join(X.columns)} + {med_var}")
            X_with_med = pd.concat([X, features[[med_var]]], axis=1)
            X_with_med_const = add_constant(X_with_med)
            full_model = OLS(y, X_with_med_const).fit()
            
            # 计算中介效应
            # 间接效应 = a * b（a: X->中介, b: 中介->Y）
            # 直接效应 = c'（X->Y, 控制中介）
            
            a_coefs = med_model.params.drop('const')
            b_coef = full_model.params[med_var]
            
            indirect_effects = a_coefs * b_coef
            total_effects = direct_model.params.drop('const')
            direct_effects = full_model.params.drop(['const', med_var])
            
            # 计算中介效应比例
            mediation_proportions = {}
            for var in indirect_effects.index:
                total_effect = total_effects.get(var, 0)
                if total_effect != 0:
                    proportion = indirect_effects[var] / total_effect
                else:
                    proportion = 0
                mediation_proportions[var] = proportion
            
            indirect_results[med_var] = {
                'a_coefficients': a_coefs,  # X -> 中介
                'b_coefficient': b_coef,    # 中介 -> Y
                'indirect_effects': indirect_effects,  # a * b
                'direct_effects': direct_effects,      # c'
                'total_effects': total_effects,        # c
                'mediation_proportions': mediation_proportions,
                'med_model_summary': med_model.summary(),
                'full_model_summary': full_model.summary()
            }
            
            # 打印中介效应结果
            print(f"\n   中介效应结果:")
            for var in indirect_effects.index:
                print(f"     {var}:")
                print(f"       总效应: {total_effects.get(var, 0):.4f}")
                print(f"       直接效应: {direct_effects.get(var, 0):.4f}")
                print(f"       间接效应: {indirect_effects[var]:.4f}")
                print(f"       中介比例: {mediation_proportions[var]:.2%}")
    
    # 可视化路径图
    print(f"\n3. 可视化路径图")
    plot_path_analysis_results(direct_model, indirect_results, outcome_var, mediation_vars)
    
    return {
        'direct_model': direct_model,
        'indirect_results': indirect_results,
        'features_used': list(X.columns),
        'outcome_var': outcome_var,
        'mediation_vars': mediation_vars
    }

def plot_path_analysis_results(direct_model, indirect_results, outcome_var, mediation_vars):
    """
    绘制路径分析结果图
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 1. 直接效应系数图
    direct_coefs = direct_model.params.drop('const')
    direct_pvalues = direct_model.pvalues.drop('const')
    
    # 按系数大小排序
    sorted_idx = np.argsort(np.abs(direct_coefs.values))[::-1]
    sorted_vars = direct_coefs.index[sorted_idx]
    sorted_coefs = direct_coefs.values[sorted_idx]
    sorted_pvalues = direct_pvalues.values[sorted_idx]
    
    # 颜色编码：红色表示显著（p<0.05）
    colors = ['red' if p < 0.05 else 'blue' for p in sorted_pvalues]
    
    axes[0].barh(range(len(sorted_vars)), sorted_coefs, color=colors, edgecolor='black')
    axes[0].axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    axes[0].set_yticks(range(len(sorted_vars)))
    axes[0].set_yticklabels(sorted_vars)
    axes[0].set_xlabel('回归系数')
    axes[0].set_title(f'直接效应: {outcome_var}')
    axes[0].grid(True, alpha=0.3, axis='x')
    
    # 添加显著性标记
    for i, (coef, p_val) in enumerate(zip(sorted_coefs, sorted_pvalues)):
        if p_val < 0.001:
            sig_mark = '***'
        elif p_val < 0.01:
            sig_mark = '**'
        elif p_val < 0.05:
            sig_mark = '*'
        else:
            sig_mark = ''
        
        if sig_mark:
            axes[0].text(coef, i, f' {sig_mark}', va='center', ha='left' if coef > 0 else 'right')
    
    # 2. 中介效应图（如果有）
    if indirect_results:
        # 选择第一个中介变量作为示例
        med_var = list(indirect_results.keys())[0]
        med_result = indirect_results[med_var]
        
        # 获取间接效应
        indirect_effects = med_result['indirect_effects']
        total_effects = med_result['total_effects']
        
        # 按间接效应大小排序
        sorted_idx = np.argsort(np.abs(indirect_effects.values))[::-1]
        sorted_vars = indirect_effects.index[sorted_idx]
        sorted_indirect = indirect_effects.values[sorted_idx]
        sorted_total = [total_effects.get(var, 0) for var in sorted_vars]
        
        # 创建分组条形图
        x = np.arange(len(sorted_vars))
        width = 0.35
        
        axes[1].barh(x - width/2, sorted_total, width, label='总效应', color='lightblue', edgecolor='black')
        axes[1].barh(x + width/2, sorted_indirect, width, label='间接效应', color='lightcoral', edgecolor='black')
        
        axes[1].set_yticks(x)
        axes[1].set_yticklabels(sorted_vars)
        axes[1].set_xlabel('效应大小')
        axes[1].set_title(f'中介效应: {med_var} → {outcome_var}')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 4. 主程序：加载数据、预处理、路径分析

# %%
def main():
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
            'c12': np.random.choice(range(1, 6), n_samples)  # 作为结果变量
        })
        print(f"创建示例数据成功，样本数: {len(df)}")
    
    # 数据预处理（使用整合的函数）
    print("\n开始数据预处理...")
    try:
        features, original_features, original_feature_names = preprocess_data_for_path(df)
        
        # 如果需要，可以将目标变量从原始数据添加到特征中
        if 'c12' in df.columns:
            # 确保索引对齐
            target = df.loc[features.index, 'c12'].copy()
            target = target.round().astype(float).clip(1, 5)
            features['c12'] = target
            print(f"已将目标变量c12添加到特征数据中")
        
        print(f"数据预处理成功!")
        print(f"综合特征形状: {features.shape}")
        print(f"综合特征列: {features.columns.tolist()}")
        
        # 显示前几行
        print("\n综合特征预览:")
        print(features.head())
        
    except Exception as e:
        print(f"数据预处理失败: {e}")
        raise
    
    # 路径分析
    print("\n" + "="*80)
    print("开始路径分析")
    print("="*80)
    
    # 定义分析配置
    # 假设c12是结果变量，time作为中介变量
    outcome_var = 'c12'
    
    # 检查结果变量是否存在
    if outcome_var not in features.columns:
        print(f"警告: 结果变量 '{outcome_var}' 不在特征数据中，使用第一个特征作为结果变量")
        outcome_var = features.columns[0]
    
    # 选择其他变量作为预测变量（排除结果变量）
    predictor_vars = [col for col in features.columns if col != outcome_var]
    
    # 选择中介变量（可以选择一个或多个）
    # 这里假设'time'作为中介变量
    mediation_vars = ['time'] if 'time' in predictor_vars else None
    
    print(f"路径分析配置:")
    print(f"  结果变量: {outcome_var}")
    print(f"  预测变量: {predictor_vars}")
    print(f"  中介变量: {mediation_vars}")
    
    # 执行路径分析
    try:
        results = path_analysis_with_processed_data(
            features=features,
            outcome_var=outcome_var,
            mediation_vars=mediation_vars
        )
        
        # 打印总结
        print_summary(results)
        
    except Exception as e:
        print(f"路径分析失败: {e}")
        raise

def print_summary(results):
    """打印路径分析结果总结"""
    print(f"\n{'='*80}")
    print("路径分析总结")
    print(f"{'='*80}")
    
    direct_model = results['direct_model']
    indirect_results = results['indirect_results']
    outcome_var = results['outcome_var']
    
    print(f"\n1. 直接效应模型:")
    print(f"   结果变量: {outcome_var}")
    print(f"   R²: {direct_model.rsquared:.4f}")
    print(f"   调整R²: {direct_model.rsquared_adj:.4f}")
    
    # 显著的直接效应
    significant_direct = direct_model.pvalues[direct_model.pvalues < 0.05].index.tolist()
    if 'const' in significant_direct:
        significant_direct.remove('const')
    
    if significant_direct:
        print(f"\n   显著的直接效应 (p < 0.05):")
        for var in significant_direct:
            coef = direct_model.params[var]
            p_val = direct_model.pvalues[var]
            print(f"     {var}: 系数={coef:.4f}, p值={p_val:.4f}")
    else:
        print(f"\n   无显著的直接效应")
    
    # 中介效应总结
    if indirect_results:
        print(f"\n2. 中介效应总结:")
        for med_var, med_result in indirect_results.items():
            print(f"   中介变量: {med_var}")
            
            # 检查中介效应是否显著
            indirect_effects = med_result['indirect_effects']
            significant_indirect = []
            
            for var, effect in indirect_effects.items():
                # 这里简化判断：如果间接效应不为0且总效应显著，则认为有中介效应
                if abs(effect) > 0.01 and var in direct_model.params.index:
                    if direct_model.pvalues[var] < 0.05:
                        significant_indirect.append(var)
            
            if significant_indirect:
                print(f"     显著的中介效应路径:")
                for var in significant_indirect:
                    total_effect = med_result['total_effects'].get(var, 0)
                    indirect_effect = indirect_effects[var]
                    proportion = med_result['mediation_proportions'].get(var, 0)
                    print(f"       {var} → {med_var} → {outcome_var}:")
                    print(f"         总效应: {total_effect:.4f}")
                    print(f"         间接效应: {indirect_effect:.4f}")
                    print(f"         中介比例: {proportion:.2%}")
            else:
                print(f"     无显著的中介效应路径")
    
    print(f"\n3. 模型诊断:")
    print(f"   F统计量: {direct_model.fvalue:.2f}")
    print(f"   F检验p值: {direct_model.f_pvalue:.4f}")
    print(f"   Durbin-Watson: {sm.stats.stattools.durbin_watson(direct_model.resid):.4f}")
    
    # 检查多重共线性
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    X = direct_model.model.exog[:, 1:]  # 排除常数项
    vif = [variance_inflation_factor(X, i) for i in range(X.shape[1])]
    
    high_vif = [(results['features_used'][i], v) for i, v in enumerate(vif) if v > 10]
    if high_vif:
        print(f"   ⚠️  多重共线性警告 (VIF > 10):")
        for var, vif_val in high_vif:
            print(f"     {var}: VIF={vif_val:.2f}")
    else:
        print(f"   ✓ 无严重的多重共线性问题 (所有VIF ≤ 10)")

# %% [markdown]
# ## 5. 运行主程序

# %%
if __name__ == "__main__":
    main()
    print("\n🎯 整合线性回归数据处理的路径分析完成！")

# %% [markdown]
# ## 6. 保存结果功能（可选）

# %%
def save_path_analysis_results(results, file_prefix="path_analysis"):
    """保存路径分析结果到文件"""
    import json
    
    # 创建结果字典
    result_dict = {
        'outcome_variable': results['outcome_var'],
        'mediation_variables': results['mediation_vars'],
        'features_used': results['features_used'],
        'direct_model_summary': str(results['direct_model'].summary()),
        'direct_model_params': results['direct_model'].params.to_dict(),
        'direct_model_pvalues': results['direct_model'].pvalues.to_dict(),
        'direct_model_rsquared': results['direct_model'].rsquared,
        'direct_model_adj_rsquared': results['direct_model'].rsquared_adj
    }
    
    # 添加中介效应结果
    if results['indirect_results']:
        indirect_dict = {}
        for med_var, med_result in results['indirect_results'].items():
            indirect_dict[med_var] = {
                'indirect_effects': med_result['indirect_effects'].to_dict(),
                'mediation_proportions': med_result['mediation_proportions'],
                'b_coefficient': float(med_result['b_coefficient'])
            }
        result_dict['indirect_effects'] = indirect_dict
    
    # 保存为JSON
    with open(f"{file_prefix}_results.json", 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 路径分析结果已保存到: {file_prefix}_results.json")
    
    # 保存为CSV（直接效应系数）
    coef_df = pd.DataFrame({
        'variable': results['direct_model'].params.index,
        'coefficient': results['direct_model'].params.values,
        'std_error': results['direct_model'].bse.values,
        't_value': results['direct_model'].tvalues.values,
        'p_value': results['direct_model'].pvalues.values,
        'significant': results['direct_model'].pvalues.values < 0.05
    })
    
    coef_df.to_csv(f"{file_prefix}_coefficients.csv", index=False, encoding='utf-8-sig')
    print(f"✅ 路径分析系数已保存到: {file_prefix}_coefficients.csv")
    
    return True

# 在主程序中调用保存函数
# 将以下代码添加到main函数的适当位置：
# if 'results' in locals():
#     save_path_analysis_results(results)