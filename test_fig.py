import matplotlib.pyplot as plt
import numpy as np
import matplotlib

# 设置中文字体，确保中文能正常显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 生成随机数据
np.random.seed(42)  # 设置随机种子以保证结果可复现
x = np.arange(1, 31)  # 横坐标：1到30
y = np.random.randn(30).cumsum()  # 纵坐标：随机游走数据

# 创建图形和坐标轴
fig, ax = plt.subplots(figsize=(12, 7))

# 绘制折线图
ax.plot(x, y, marker='o', linestyle='-', linewidth=2, markersize=6, 
        color='steelblue', markerfacecolor='lightcoral', markeredgecolor='darkred')

# 设置横纵轴标签（中文）
ax.set_xlabel('时间 (天)', fontsize=14, fontweight='bold')
ax.set_ylabel('销售额 (万元)', fontsize=14, fontweight='bold')

# 设置标题
ax.set_title('月度销售额变化趋势图', fontsize=16, fontweight='bold', pad=20)

# 设置网格
ax.grid(True, linestyle='--', alpha=0.7)

# 设置坐标轴范围
ax.set_xlim(0, 31)
ax.set_ylim(min(y)-2, max(y)+2)

# 添加数据标签（每隔3个点显示一次）
for i in range(0, len(x), 3):
    ax.text(x[i], y[i]+0.3, f'{y[i]:.1f}', ha='center', fontsize=9)

# 添加一些装饰元素
# 标记最高点和最低点
max_idx = np.argmax(y)
min_idx = np.argmin(y)

ax.annotate(f'最高点: {y[max_idx]:.1f}', 
            xy=(x[max_idx], y[max_idx]), 
            xytext=(x[max_idx]+2, y[max_idx]+1),
            arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
            fontsize=10, color='red', fontweight='bold')

ax.annotate(f'最低点: {y[min_idx]:.1f}', 
            xy=(x[min_idx], y[min_idx]), 
            xytext=(x[min_idx]-4, y[min_idx]-2),
            arrowprops=dict(arrowstyle='->', color='green', lw=1.5),
            fontsize=10, color='green', fontweight='bold')

# 在右上角添加统计信息
stats_text = f"""统计信息:
平均值: {np.mean(y):.2f}
最大值: {np.max(y):.2f}
最小值: {np.min(y):.2f}
总增长: {y[-1]-y[0]:.2f}"""
ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
        fontsize=10, verticalalignment='top',
        horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# 调整布局
plt.tight_layout()

# 显示图形
plt.show()

# 保存图形到文件（可选）
# plt.savefig('随机折线图.png', dpi=300, bbox_inches='tight')
# print("图形已保存为'随机折线图.png'")