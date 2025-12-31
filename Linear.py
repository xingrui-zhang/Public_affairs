# %% [markdown]
# ## 多元回归分析检验Weighted Average模型显著性

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

# 自定义显示函数
def display_dataframe(df, title=""):
    """统一的DataFrame显示函数"""
    print(f"\n{'='*80}")
    print(f"{title}")
    print(f"{'='*80}")
    if hasattr(df, 'to_string'):
        print(df.to_string())
    else:
        print(df)
    print(f"{'='*80}\n")

# %% [markdown]
# ## 1. 准备数据

# %%
# 假设我们已经有了预测结果，这里从前面代码中获取
# 如果是从文件读取，可以使用以下代码：
# output_data = pd.read_csv('model_fusion_predictions.csv')
# y_test = output_data['True_Value']
# weighted_avg_predictions = output_data['Weighted_Average']

# 这里我们使用之前代码中的变量（如果重新运行需要确保这些变量存在）
try:
    # 如果变量存在，直接使用
    print("使用内存中的预测数据...")
    print(f"真实值样本数: {len(y_test)}")
    print(f"加权平均预测值样本数: {len(weighted_avg_predictions)}")
except NameError:
    # 如果变量不存在，从文件中读取或重新计算
    print("从文件中读取预测数据...")
    try:
        output_data = pd.read_csv('model_fusion_predictions.csv')
        y_test = output_data['True_Value']
        weighted_avg_predictions = output_data['Weighted_Average']
    except FileNotFoundError:
        print("文件不存在，需要先运行模型融合代码生成预测结果")
        # 这里可以添加重新计算的代码，或者退出
        raise

# 创建数据框用于回归分析
regression_data = pd.DataFrame({
    'True_Value': y_test,
    'Weighted_Avg_Prediction': weighted_avg_predictions
})

# 添加其他单模型的预测值作为控制变量（用于多元回归）
for model_name in base_models.keys():
    regression_data[f'Single_{model_name}'] = predictions_df[model_name].values

# 显示数据基本信息
print(f"\n回归分析数据形状: {regression_data.shape}")
print(f"数据列: {list(regression_data.columns)}")

# 显示数据前几行
display_dataframe(regression_data.head(), "回归分析数据（前5行）")

# 显示数据描述性统计
display_dataframe(regression_data.describe(), "数据描述性统计")

# %% [markdown]
# ## 2. 一元线性回归分析（简单回归）

# %% [markdown]
# ### 2.1 使用statsmodels进行一元回归

# %%
print("\n" + "="*80)
print("一元线性回归分析：真实值 ~ 加权平均预测值")
print("="*80)

# 准备数据
X_simple = regression_data['Weighted_Avg_Prediction']
y = regression_data['True_Value']

# 添加常数项（截距）
X_simple_const = sm.add_constant(X_simple)

# 创建并拟合模型
simple_model = sm.OLS(y, X_simple_const)
simple_results = simple_model.fit()

# 显示回归结果
print(simple_results.summary())

# 提取关键统计量
simple_r_squared = simple_results.rsquared
simple_adj_r_squared = simple_results.rsquared_adj
simple_f_statistic = simple_results.fvalue
simple_f_pvalue = simple_results.f_pvalue
simple_coef = simple_results.params['Weighted_Avg_Prediction']
simple_coef_pvalue = simple_results.pvalues['Weighted_Avg_Prediction']
simple_coef_std_err = simple_results.bse['Weighted_Avg_Prediction']
simple_coef_ci_lower = simple_results.conf_int().loc['Weighted_Avg_Prediction', 0]
simple_coef_ci_upper = simple_results.conf_int().loc['Weighted_Avg_Prediction', 1]

print("\n关键统计量总结:")
print(f"  决定系数(R²): {simple_r_squared:.6f}")
print(f"  调整后R²: {simple_adj_r_squared:.6f}")
print(f"  F统计量: {simple_f_statistic:.6f}")
print(f"  F检验P值: {simple_f_pvalue:.6f}")
print(f"  加权平均预测值系数: {simple_coef:.6f}")
print(f"  系数标准误差: {simple_coef_std_err:.6f}")
print(f"  系数t检验P值: {simple_coef_pvalue:.6f}")
print(f"  系数95%置信区间: [{simple_coef_ci_lower:.6f}, {simple_coef_ci_upper:.6f}]")

# 显著性判断
alpha = 0.05
if simple_coef_pvalue < alpha:
    print(f"\n  ✅ 统计显著: 加权平均预测值对真实值有显著影响 (p = {simple_coef_pvalue:.6f} < {alpha})")
    if simple_coef > 0:
        print(f"  → 正向影响: 加权平均预测值每增加1单位，真实值增加{simple_coef:.4f}单位")
    else:
        print(f"  → 负向影响: 加权平均预测值每增加1单位，真实值减少{abs(simple_coef):.4f}单位")
else:
    print(f"\n  ❌ 统计不显著: 加权平均预测值对真实值无显著影响 (p = {simple_coef_pvalue:.6f} ≥ {alpha})")

print("\n" + "="*80)

# %% [markdown]
# ### 2.2 一元回归可视化

# %%
# 创建可视化
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# 1. 散点图与回归线
axes[0, 0].scatter(regression_data['Weighted_Avg_Prediction'], 
                  regression_data['True_Value'], 
                  alpha=0.6, edgecolors='w', linewidth=0.5)
# 绘制回归线
x_range = np.linspace(regression_data['Weighted_Avg_Prediction'].min(),
                     regression_data['Weighted_Avg_Prediction'].max(), 100)
y_pred_line = simple_results.params['const'] + simple_results.params['Weighted_Avg_Prediction'] * x_range
axes[0, 0].plot(x_range, y_pred_line, 'r-', linewidth=2, label='回归线')
axes[0, 0].plot([regression_data['Weighted_Avg_Prediction'].min(), regression_data['Weighted_Avg_Prediction'].max()],
               [regression_data['True_Value'].min(), regression_data['True_Value'].max()],
               'k--', alpha=0.5, label='完美预测线')
axes[0, 0].set_xlabel('加权平均预测值')
axes[0, 0].set_ylabel('真实值')
axes[0, 0].set_title('散点图与回归线')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. 残差图
residuals = simple_results.resid
axes[0, 1].scatter(regression_data['Weighted_Avg_Prediction'], residuals, 
                  alpha=0.6, edgecolors='w', linewidth=0.5)
axes[0, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
axes[0, 1].set_xlabel('加权平均预测值')
axes[0, 1].set_ylabel('残差')
axes[0, 1].set_title('残差图')
axes[0, 1].grid(True, alpha=0.3)

# 3. 残差直方图
axes[0, 2].hist(residuals, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
axes[0, 2].axvline(x=0, color='r', linestyle='--', linewidth=2)
axes[0, 2].set_xlabel('残差')
axes[0, 2].set_ylabel('频数')
axes[0, 2].set_title('残差分布直方图')
axes[0, 2].grid(True, alpha=0.3)

# 4. Q-Q图（正态性检验）
from scipy import stats
sm.qqplot(residuals, line='45', fit=True, ax=axes[1, 0])
axes[1, 0].set_title('残差Q-Q图（正态性检验）')
axes[1, 0].grid(True, alpha=0.3)

# 5. 预测值vs拟合值
fitted_values = simple_results.fittedvalues
axes[1, 1].scatter(fitted_values, regression_data['True_Value'], 
                  alpha=0.6, edgecolors='w', linewidth=0.5)
axes[1, 1].plot([fitted_values.min(), fitted_values.max()],
               [fitted_values.min(), fitted_values.max()],
               'r--', linewidth=2)
axes[1, 1].set_xlabel('拟合值')
axes[1, 1].set_ylabel('真实值')
axes[1, 1].set_title('拟合值 vs 真实值')
axes[1, 1].grid(True, alpha=0.3)

# 6. 杠杆值 vs 标准化残差
from statsmodels.graphics.regressionplots import plot_leverage_resid2
# 这里简化处理，绘制标准化残差平方 vs 预测值
standardized_residuals = simple_results.resid_pearson
axes[1, 2].scatter(fitted_values, standardized_residuals**2, 
                  alpha=0.6, edgecolors='w', linewidth=0.5)
axes[1, 2].axhline(y=4, color='r', linestyle='--', linewidth=1, alpha=0.7, label='异常值阈值(4)')
axes[1, 2].set_xlabel('拟合值')
axes[1, 2].set_ylabel('标准化残差平方')
axes[1, 2].set_title('异常值检测')
axes[1, 2].legend()
axes[1, 2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. 多元线性回归分析（控制其他模型的影响）

# %% [markdown]
# ### 3.1 构建多元回归模型

# %%
print("\n" + "="*80)
print("多元线性回归分析：控制其他单模型的影响")
print("="*80)

# 准备多元回归数据
# 自变量：加权平均预测值 + 所有单模型的预测值
X_multi = regression_data.drop('True_Value', axis=1)
X_multi_const = sm.add_constant(X_multi)

# 创建并拟合多元回归模型
multi_model = sm.OLS(y, X_multi_const)
multi_results = multi_model.fit()

# 显示回归结果
print(multi_results.summary())

# 提取关键统计量
multi_r_squared = multi_results.rsquared
multi_adj_r_squared = multi_results.rsquared_adj
multi_f_statistic = multi_results.fvalue
multi_f_pvalue = multi_results.f_pvalue
multi_weighted_coef = multi_results.params['Weighted_Avg_Prediction']
multi_weighted_pvalue = multi_results.pvalues['Weighted_Avg_Prediction']

print("\n多元回归关键统计量:")
print(f"  决定系数(R²): {multi_r_squared:.6f}")
print(f"  调整后R²: {multi_adj_r_squared:.6f}")
print(f"  F统计量: {multi_f_statistic:.6f}")
print(f"  F检验P值: {multi_f_pvalue:.6f}")
print(f"  加权平均预测值系数: {multi_weighted_coef:.6f}")
print(f"  加权平均预测值系数P值: {multi_weighted_pvalue:.6f}")

# 显著性判断
if multi_weighted_pvalue < alpha:
    print(f"\n  ✅ 多元回归中统计显著: 控制其他模型后，加权平均预测值对真实值仍有显著影响")
    print(f"    (p = {multi_weighted_pvalue:.6f} < {alpha})")
    if multi_weighted_coef > 0:
        print(f"  → 正向影响: 控制其他模型后，加权平均预测值每增加1单位，真实值增加{multi_weighted_coef:.4f}单位")
    else:
        print(f"  → 负向影响: 控制其他模型后，加权平均预测值每增加1单位，真实值减少{abs(multi_weighted_coef):.4f}单位")
else:
    print(f"\n  ❌ 多元回归中统计不显著: 控制其他模型后，加权平均预测值对真实值无显著影响")
    print(f"    (p = {multi_weighted_pvalue:.6f} ≥ {alpha})")

print("\n" + "="*80)

# %% [markdown]
# ### 3.2 多元回归诊断

# %%
print("\n多元回归诊断分析")
print("-"*50)

# 1. 多重共线性检测（VIF）
print("\n1. 方差膨胀因子(VIF) - 多重共线性检测:")
vif_data = pd.DataFrame()
vif_data["Variable"] = X_multi_const.columns
vif_data["VIF"] = [variance_inflation_factor(X_multi_const.values, i) 
                  for i in range(X_multi_const.shape[1])]

# 按VIF值排序
vif_data = vif_data.sort_values("VIF", ascending=False)
display_dataframe(vif_data, "方差膨胀因子(VIF)")

# 解释VIF值
print("VIF值解释:")
print("  VIF < 5: 无多重共线性问题")
print("  5 ≤ VIF < 10: 中度多重共线性")
print("  VIF ≥ 10: 严重多重共线性")

high_vif_count = len(vif_data[vif_data['VIF'] >= 5])
if high_vif_count == 0:
    print("  ✅ 所有变量的VIF值均小于5，无多重共线性问题")
elif high_vif_count <= 2:
    print(f"  ⚠  {high_vif_count}个变量的VIF值≥5，存在中度多重共线性")
else:
    print(f"  ❌  {high_vif_count}个变量的VIF值≥5，存在严重多重共线性")

# 2. 残差正态性检验
print("\n2. 残差正态性检验:")
multi_residuals = multi_results.resid

# Shapiro-Wilk检验
from scipy.stats import shapiro
shapiro_stat, shapiro_p = shapiro(multi_residuals)
print(f"  Shapiro-Wilk检验:")
print(f"    统计量: {shapiro_stat:.4f}")
print(f"    P值: {shapiro_p:.6f}")

if shapiro_p > 0.05:
    print(f"  ✅ 残差服从正态分布 (p > 0.05)")
else:
    print(f"  ❌ 残差不服从正态分布 (p ≤ 0.05)")

# 3. 异方差性检验（Breusch-Pagan检验）
print("\n3. 异方差性检验 (Breusch-Pagan检验):")
from statsmodels.stats.diagnostic import het_breuschpagan
bp_test = het_breuschpagan(multi_residuals, X_multi_const)
bp_stat, bp_pvalue, _, _ = bp_test
print(f"  Breusch-Pagan检验:")
print(f"    统计量: {bp_stat:.4f}")
print(f"    P值: {bp_pvalue:.6f}")

if bp_pvalue > 0.05:
    print(f"  ✅ 无异方差性 (p > 0.05)")
else:
    print(f"  ❌ 存在异方差性 (p ≤ 0.05)")

# 4. 自相关性检验（Durbin-Watson检验）
print("\n4. 自相关性检验 (Durbin-Watson检验):")
from statsmodels.stats.stattools import durbin_watson
dw_stat = durbin_watson(multi_residuals)
print(f"  Durbin-Watson统计量: {dw_stat:.4f}")

if 1.5 < dw_stat < 2.5:
    print(f"  ✅ 无自相关性 (1.5 < DW < 2.5)")
elif dw_stat <= 1.5:
    print(f"  ❌ 存在正自相关性 (DW ≤ 1.5)")
else:
    print(f"  ❌ 存在负自相关性 (DW ≥ 2.5)")

print("\n" + "="*50)

# %% [markdown]
# ### 3.3 多元回归系数可视化

# %%
# 提取多元回归系数和置信区间
coefficients = multi_results.params.drop('const')
coef_errors = multi_results.bse.drop('const')
coef_pvalues = multi_results.pvalues.drop('const')
conf_int = multi_results.conf_int().drop('const')

# 创建系数可视化
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 1. 系数点图
y_pos = np.arange(len(coefficients))
axes[0].errorbar(coefficients.values, y_pos, 
                xerr=coef_errors.values, 
                fmt='o', color='steelblue', 
                ecolor='lightcoral', elinewidth=2, capsize=5)
axes[0].axvline(x=0, color='red', linestyle='--', alpha=0.5)
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(coefficients.index, fontsize=10)
axes[0].set_xlabel('回归系数')
axes[0].set_title('多元回归系数估计（带标准误差）')
axes[0].grid(True, alpha=0.3, axis='x')

# 在点上添加p值标记
for i, (coef, pval) in enumerate(zip(coefficients.values, coef_pvalues.values)):
    if pval < 0.001:
        sig_mark = '***'
    elif pval < 0.01:
        sig_mark = '**'
    elif pval < 0.05:
        sig_mark = '*'
    else:
        sig_mark = 'ns'
    
    axes[0].text(coef + (coef_errors.values[i] * 1.2), y_pos[i], 
                sig_mark, ha='center', va='center', fontsize=12)

# 2. 系数森林图（Forest Plot）
axes[1].errorbar(range(len(coefficients)), coefficients.values,
                xerr=[coefficients.values - conf_int[0].values, 
                     conf_int[1].values - coefficients.values],
                fmt='o', color='darkgreen', ecolor='orange', 
                elinewidth=2, capsize=5)
axes[1].axvline(x=0, color='red', linestyle='--', alpha=0.7, linewidth=2)
axes[1].set_xlabel('回归系数')
axes[1].set_title('回归系数森林图（带95%置信区间）')
axes[1].set_yticks(range(len(coefficients)))
axes[1].set_yticklabels(coefficients.index, fontsize=10)
axes[1].grid(True, alpha=0.3, axis='x')

# 添加显著性标记
for i, (coef, pval) in enumerate(zip(coefficients.values, coef_pvalues.values)):
    if pval < 0.05:
        axes[1].scatter(coef, i, color='red', s=100, zorder=5)

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 3.4 模型比较：简单回归 vs 多元回归

# %%
print("\n" + "="*80)
print("模型比较：简单回归 vs 多元回归")
print("="*80)

# 创建比较表
comparison_data = {
    '指标': ['决定系数(R²)', '调整后R²', 'F统计量', 'F检验P值', 
            '加权平均系数', '加权平均系数P值', '模型自由度', '残差自由度'],
    '简单回归': [
        f"{simple_r_squared:.6f}",
        f"{simple_adj_r_squared:.6f}",
        f"{simple_f_statistic:.6f}",
        f"{simple_f_pvalue:.6f}",
        f"{simple_coef:.6f}",
        f"{simple_coef_pvalue:.6f}",
        f"{simple_results.df_model:.0f}",
        f"{simple_results.df_resid:.0f}"
    ],
    '多元回归': [
        f"{multi_r_squared:.6f}",
        f"{multi_adj_r_squared:.6f}",
        f"{multi_f_statistic:.6f}",
        f"{multi_f_pvalue:.6f}",
        f"{multi_weighted_coef:.6f}",
        f"{multi_weighted_pvalue:.6f}",
        f"{multi_results.df_model:.0f}",
        f"{multi_results.df_resid:.0f}"
    ],
    '差异': [
        f"{multi_r_squared - simple_r_squared:+.6f}",
        f"{multi_adj_r_squared - simple_adj_r_squared:+.6f}",
        f"{multi_f_statistic - simple_f_statistic:+.6f}",
        f"{multi_f_pvalue - simple_f_pvalue:+.6f}",
        f"{multi_weighted_coef - simple_coef:+.6f}",
        f"{multi_weighted_pvalue - simple_coef_pvalue:+.6f}",
        f"{multi_results.df_model - simple_results.df_model:+.0f}",
        f"{multi_results.df_resid - simple_results.df_resid:+.0f}"
    ]
}

comparison_df = pd.DataFrame(comparison_data)
display_dataframe(comparison_df, "模型比较表")

# 模型选择统计量
print("\n模型选择统计量:")
print(f"  简单回归 AIC: {simple_results.aic:.4f}")
print(f"  多元回归 AIC: {multi_results.aic:.4f}")
print(f"  简单回归 BIC: {simple_results.bic:.4f}")
print(f"  多元回归 BIC: {multi_results.bic:.4f}")

# AIC和BIC比较（值越小越好）
if multi_results.aic < simple_results.aic:
    print(f"  ✅ 多元回归AIC更低，可能更适合")
else:
    print(f"  ⚠  简单回归AIC更低，可能更简洁")

if multi_results.bic < simple_results.bic:
    print(f"  ✅ 多元回归BIC更低，可能更适合")
else:
    print(f"  ⚠  简单回归BIC更低，可能更简洁")

# 似然比检验（比较嵌套模型）
print(f"\n似然比检验（比较简单回归和多元回归）:")
llr_stat = 2 * (multi_results.llf - simple_results.llf)
llr_df = multi_results.df_model - simple_results.df_model
llr_pvalue = 1 - stats.chi2.cdf(llr_stat, llr_df)

print(f"  似然比统计量: {llr_stat:.4f}")
print(f"  自由度: {llr_df}")
print(f"  P值: {llr_pvalue:.6f}")

if llr_pvalue < 0.05:
    print(f"  ✅ 多元回归显著优于简单回归 (p < 0.05)")
else:
    print(f"  ⚠  多元回归未显著优于简单回归 (p ≥ 0.05)")

print("\n" + "="*80)

# %% [markdown]
# ### 3.5 部分回归图（Partial Regression Plot）

# %%
# 创建部分回归图（展示加权平均预测值的净效应）
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 1. 部分回归图 - 手动计算
# 计算控制其他变量后，加权平均预测值和真实值的净关系
from sklearn.linear_model import LinearRegression

# 控制变量：所有单模型预测值
control_vars = [col for col in X_multi.columns if col != 'Weighted_Avg_Prediction']

if len(control_vars) > 0:
    # 回归1：加权平均预测值对控制变量回归
    X_control = X_multi[control_vars]
    y_weighted = X_multi['Weighted_Avg_Prediction']
    model1 = LinearRegression().fit(X_control, y_weighted)
    weighted_resid = y_weighted - model1.predict(X_control)
    
    # 回归2：真实值对控制变量回归
    y_true = regression_data['True_Value']
    model2 = LinearRegression().fit(X_control, y_true)
    true_resid = y_true - model2.predict(X_control)
    
    # 绘制部分回归图
    axes[0].scatter(weighted_resid, true_resid, alpha=0.6, edgecolors='w', linewidth=0.5)
    
    # 拟合净关系线
    net_model = LinearRegression().fit(weighted_resid.values.reshape(-1, 1), true_resid)
    x_range = np.linspace(weighted_resid.min(), weighted_resid.max(), 100)
    y_net_pred = net_model.predict(x_range.reshape(-1, 1))
    axes[0].plot(x_range, y_net_pred, 'r-', linewidth=2)
    
    axes[0].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[0].axvline(x=0, color='k', linestyle='--', alpha=0.3)
    axes[0].set_xlabel('加权平均预测值（控制其他模型后）')
    axes[0].set_ylabel('真实值（控制其他模型后）')
    axes[0].set_title('部分回归图：加权平均预测值的净效应')
    axes[0].grid(True, alpha=0.3)
    
    # 添加回归线方程
    net_coef = net_model.coef_[0]
    net_intercept = net_model.intercept_
    axes[0].text(0.05, 0.95, f'y = {net_coef:.4f}x + {net_intercept:.4f}',
                transform=axes[0].transAxes, fontsize=12,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
else:
    axes[0].text(0.5, 0.5, '无控制变量', 
                ha='center', va='center', fontsize=14)
    axes[0].set_title('部分回归图（无控制变量）')

# 2. 增量R²贡献图
# 计算每个变量对R²的增量贡献
incremental_r2 = {}
base_vars = []

# 逐步添加变量并计算R²
for var in X_multi.columns:
    current_vars = base_vars + [var]
    X_current = X_multi[current_vars]
    X_current_const = sm.add_constant(X_current)
    
    current_model = sm.OLS(y, X_current_const).fit()
    incremental_r2[var] = current_model.rsquared - (incremental_r2.get('_previous', 0))
    incremental_r2['_previous'] = current_model.rsquared
    
    base_vars = current_vars

# 删除临时变量
del incremental_r2['_previous']

# 绘制增量贡献图
vars_ordered = list(incremental_r2.keys())
r2_values = [incremental_r2[var] for var in vars_ordered]
cumulative_r2 = np.cumsum(r2_values)

axes[1].bar(vars_ordered, r2_values, alpha=0.7, label='增量R²')
axes[1].plot(vars_ordered, cumulative_r2, 'ro-', linewidth=2, markersize=8, label='累积R²')
axes[1].set_xlabel('变量')
axes[1].set_ylabel('R²贡献')
axes[1].set_title('变量对R²的增量贡献')
axes[1].legend()
axes[1].tick_params(axis='x', rotation=45)
axes[1].grid(True, alpha=0.3, axis='y')

# 在柱子上添加数值
for i, (var, r2_val) in enumerate(zip(vars_ordered, r2_values)):
    axes[1].text(i, r2_val + 0.01, f'{r2_val:.4f}', 
                ha='center', va='bottom', fontsize=9, rotation=0)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. 稳健性检验

# %%
print("\n" + "="*80)
print("稳健性检验")
print("="*80)

# 1. 使用稳健标准误
print("\n1. 稳健标准误回归（处理异方差）:")
robust_results = multi_model.fit(cov_type='HC3')  # HC3是最稳健的估计方法
print(f"  加权平均预测值系数（稳健）: {robust_results.params['Weighted_Avg_Prediction']:.6f}")
print(f"  稳健标准误: {robust_results.bse['Weighted_Avg_Prediction']:.6f}")
print(f"  稳健t检验P值: {robust_results.pvalues['Weighted_Avg_Prediction']:.6f}")

# 比较普通标准误和稳健标准误
print(f"\n  标准误比较:")
print(f"    普通标准误: {multi_results.bse['Weighted_Avg_Prediction']:.6f}")
print(f"    稳健标准误: {robust_results.bse['Weighted_Avg_Prediction']:.6f}")
print(f"    比率: {robust_results.bse['Weighted_Avg_Prediction']/multi_results.bse['Weighted_Avg_Prediction']:.4f}")

if robust_results.pvalues['Weighted_Avg_Prediction'] < 0.05:
    print(f"  ✅ 稳健标准误下仍显著")
else:
    print(f"  ❌ 稳健标准误下不显著")

# 2. 使用不同子样本检验稳健性
print("\n2. 子样本稳健性检验:")
np.random.seed(42)
subsample_results = []

for i in range(3):  # 进行3次不同的子样本分析
    # 随机抽取80%的样本
    subsample_idx = np.random.choice(len(regression_data), 
                                    size=int(0.8 * len(regression_data)), 
                                    replace=False)
    subsample_data = regression_data.iloc[subsample_idx]
    
    X_sub = subsample_data.drop('True_Value', axis=1)
    y_sub = subsample_data['True_Value']
    X_sub_const = sm.add_constant(X_sub)
    
    sub_model = sm.OLS(y_sub, X_sub_const).fit()
    weighted_coef = sub_model.params['Weighted_Avg_Prediction']
    weighted_pvalue = sub_model.pvalues['Weighted_Avg_Prediction']
    
    subsample_results.append({
        '子样本': i+1,
        '样本量': len(subsample_idx),
        '系数': weighted_coef,
        'P值': weighted_pvalue,
        '显著': weighted_pvalue < 0.05
    })

subsample_df = pd.DataFrame(subsample_results)
display_dataframe(subsample_df, "子样本稳健性检验")

# 检查一致性
consistent_count = sum(subsample_df['显著'])
if consistent_count == 3:
    print("  ✅ 在所有子样本中均显著，结果稳健")
elif consistent_count >= 2:
    print(f"  ⚠  在{consistent_count}/3个子样本中显著，结果较稳健")
else:
    print(f"  ❌ 仅在{consistent_count}/3个子样本中显著，结果不稳健")

# 3. 使用岭回归处理多重共线性
print("\n3. 岭回归（处理多重共线性）:")
from sklearn.linear_model import RidgeCV

# 准备数据（不添加常数项，因为RidgeCV会处理）
X_ridge = X_multi.values
y_ridge = y.values

# 使用交叉验证选择最佳alpha
alphas = np.logspace(-3, 3, 50)
ridge_cv = RidgeCV(alphas=alphas, cv=5)
ridge_cv.fit(X_ridge, y_ridge)

# 获取系数
ridge_coef = dict(zip(X_multi.columns, ridge_cv.coef_))
ridge_weighted_coef = ridge_coef['Weighted_Avg_Prediction']

print(f"  最佳alpha值: {ridge_cv.alpha_:.6f}")
print(f"  加权平均预测值系数（岭回归）: {ridge_weighted_coef:.6f}")
print(f"  普通多元回归系数: {multi_weighted_coef:.6f}")
print(f"  差异: {abs(ridge_weighted_coef - multi_weighted_coef):.6f}")

if ridge_weighted_coef * multi_weighted_coef > 0:  # 同号
    print(f"  ✅ 岭回归与普通回归系数方向一致")
else:
    print(f"  ❌ 岭回归与普通回归系数方向不一致")

print("\n" + "="*80)

# %% [markdown]
# ## 5. 综合结论与报告

# %%
print("\n" + "="*80)
print("多元回归分析综合结论")
print("="*80)

# 收集所有关键结果
conclusion_data = {
    '分析维度': [
        '一元回归显著性',
        '多元回归显著性（控制其他模型）',
        '系数大小',
        '系数方向',
        '模型解释力（R²）',
        '多重共线性',
        '残差正态性',
        '异方差性',
        '自相关性',
        '稳健性检验',
        '综合评估'
    ],
    '结果': [
        '显著' if simple_coef_pvalue < 0.05 else '不显著',
        '显著' if multi_weighted_pvalue < 0.05 else '不显著',
        f"{abs(multi_weighted_coef):.4f}",
        '正向' if multi_weighted_coef > 0 else '负向',
        f"{multi_r_squared:.4f} ({multi_r_squared*100:.1f}%)",
        '无问题' if high_vif_count == 0 else f'中度({high_vif_count}个变量VIF≥5)',
        '是' if shapiro_p > 0.05 else '否',
        '无' if bp_pvalue > 0.05 else '有',
        '无' if 1.5 < dw_stat < 2.5 else '有',
        '稳健' if consistent_count >= 2 else '不稳健',
        '推荐使用' if (multi_weighted_pvalue < 0.05 and multi_r_squared > 0.1 and 
                    high_vif_count == 0 and consistent_count >= 2) else '谨慎使用'
    ],
    '判断标准': [
        'p < 0.05',
        'p < 0.05',
        '绝对值大小',
        '正/负',
        'R² > 0.1为可接受',
        'VIF < 5',
        'Shapiro p > 0.05',
        'BP p > 0.05',
        '1.5 < DW < 2.5',
        '≥2/3子样本显著',
        '综合所有指标'
    ]
}

conclusion_df = pd.DataFrame(conclusion_data)
display_dataframe(conclusion_df, "多元回归分析综合结论")

# 最终建议
print("\n📋 最终建议:")

if multi_weighted_pvalue < 0.05:
    print(f"  1. 加权平均模型对真实值有显著影响")
    print(f"     系数: {multi_weighted_coef:.4f} (p = {multi_weighted_pvalue:.6f})")
    
    if multi_weighted_coef > 0:
        print(f"     方向: 正向影响")
    else:
        print(f"     方向: 负向影响")
    
    print(f"  2. 模型解释力: R² = {multi_r_squared:.4f}")
    if multi_r_squared > 0.3:
        print(f"     解释力较强")
    elif multi_r_squared > 0.1:
        print(f"     解释力中等")
    else:
        print(f"     解释力较弱")
    
    print(f"  3. 模型诊断:")
    print(f"     - 多重共线性: {'无问题' if high_vif_count == 0 else '存在问题'}")
    print(f"     - 残差正态性: {'满足' if shapiro_p > 0.05 else '不满足'}")
    print(f"     - 异方差性: {'无' if bp_pvalue > 0.05 else '有'}")
    
    if (high_vif_count == 0 and shapiro_p > 0.05 and bp_pvalue > 0.05):
        print(f"  4. 模型假设基本满足，结果可靠")
    else:
        print(f"  4. 模型假设存在一些问题，需谨慎解释")
    
    if multi_weighted_pvalue < 0.01:
        print(f"  5. 显著性很强 (p < 0.01)，结果稳健")
    elif multi_weighted_pvalue < 0.05:
        print(f"  5. 显著 (p < 0.05)，结果可接受")
else:
    print(f"  1. 加权平均模型对真实值无显著影响 (p = {multi_weighted_pvalue:.4f})")
    print(f"  2. 不建议仅依赖加权平均模型进行预测")
    print(f"  3. 建议尝试其他融合方法或特征工程")

print(f"\n🔬 进一步分析建议:")
print(f"  1. 尝试不同的加权策略")
print(f"  2. 考虑非线性关系（如添加平方项）")
print(f"  3. 检查异常值对结果的影响")
print(f"  4. 增加样本量以提高统计功效")

print("\n" + "="*80)

# %% [markdown]
# ## 6. 保存分析结果

# %%
# 保存所有回归分析结果
results_to_save = {
    '一元回归': {
        'R²': simple_r_squared,
        '调整R²': simple_adj_r_squared,
        'F统计量': simple_f_statistic,
        'F检验P值': simple_f_pvalue,
        '系数': simple_coef,
        '系数P值': simple_coef_pvalue,
        '系数标准误': simple_coef_std_err,
        '系数95%CI下限': simple_coef_ci_lower,
        '系数95%CI上限': simple_coef_ci_upper
    },
    '多元回归': {
        'R²': multi_r_squared,
        '调整R²': multi_adj_r_squared,
        'F统计量': multi_f_statistic,
        'F检验P值': multi_f_pvalue,
        '加权平均系数': multi_weighted_coef,
        '加权平均系数P值': multi_weighted_pvalue
    },
    '模型诊断': {
        '最大VIF': vif_data['VIF'].max(),
        'VIF≥5的变量数': high_vif_count,
        '残差正态性P值': shapiro_p,
        '异方差性P值': bp_pvalue,
        'Durbin-Watson统计量': dw_stat
    },
    '稳健性检验': {
        '稳健标准误系数': robust_results.params['Weighted_Avg_Prediction'],
        '稳健标准误P值': robust_results.pvalues['Weighted_Avg_Prediction'],
        '子样本显著比例': f"{consistent_count}/3",
        '岭回归系数': ridge_weighted_coef
    }
}

# 转换为DataFrame
results_df = pd.DataFrame(results_to_save)
results_df.to_csv('weighted_average_regression_results.csv', index=True, encoding='utf-8-sig')
print(f"✅ 回归分析结果已保存到: weighted_average_regression_results.csv")

# 保存详细回归结果（包含所有变量）
detailed_results = pd.DataFrame({
    '变量': multi_results.params.index,
    '系数': multi_results.params.values,
    '标准误': multi_results.bse.values,
    't值': multi_results.tvalues.values,
    'P值': multi_results.pvalues.values,
    '95%CI下限': multi_results.conf_int()[0].values,
    '95%CI上限': multi_results.conf_int()[1].values
})

detailed_results.to_csv('detailed_regression_results.csv', index=False, encoding='utf-8-sig')
print(f"✅ 详细回归结果已保存到: detailed_regression_results.csv")

# 保存模型诊断结果
diagnostics_df = pd.DataFrame({
    '检验': ['Shapiro-Wilk正态性检验', 'Breusch-Pagan异方差检验', 'Durbin-Watson自相关检验'],
    '统计量': [shapiro_stat, bp_stat, dw_stat],
    'P值': [shapiro_p, bp_pvalue, np.nan],
    '结论': [
        '正态' if shapiro_p > 0.05 else '非正态',
        '无异方差' if bp_pvalue > 0.05 else '有异方差',
        '无自相关' if 1.5 < dw_stat < 2.5 else '有自相关'
    ]
})

diagnostics_df.to_csv('regression_diagnostics.csv', index=False, encoding='utf-8-sig')
print(f"✅ 模型诊断结果已保存到: regression_diagnostics.csv")

print("\n🎯 多元回归分析完成！")