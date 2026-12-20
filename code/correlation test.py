import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

#CSV 路径
csv_path = r"/Users/yangxintian/Desktop/1.28 Dt1.csv"

# 读取 CSV（自动识别分隔符）
df = pd.read_csv(csv_path, sep=None, engine='python')
df.columns = [c.strip() for c in df.columns]

if len(df.columns) == 1:
    df = pd.read_csv(csv_path, sep=',')
    df.columns = [c.strip() for c in df.columns]

print("识别到的列名：", df.columns.tolist())

required_cols = ['ERD', 'Attentional index', 'Engagement index']
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"缺少列: {col}")

# IQR outlier 剔除（subject-level）
def remove_outliers_subject_level(df, cols, factor=1.5):
    mask = np.ones(len(df), dtype=bool)

    for col in cols:
        x = df[col].values
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr

        col_mask = (x >= lower) & (x <= upper)
        mask &= col_mask

    return df[mask]

# outlier 剔除
df_clean = remove_outliers_subject_level(
    df,
    cols=['ERD', 'Attentional index', 'Engagement index'],
    factor=1.5
)

print(f"\n🧹 Outlier removal: {len(df_clean)} / {len(df)} subjects retained")

# image and Pearson r
def plot_correlation(df, x_col, y_col, color):
    x = df[x_col]
    y = df[y_col]

    r, p = pearsonr(x, y)
    print(f"{x_col} ~ {y_col}: r = {r:.4f}, p = {p:.4f}")

    plt.figure(figsize=(8, 6))
    plt.scatter(x, y, color=color, alpha=0.75)

    coef = np.polyfit(x, y, 1)
    y_fit = np.polyval(coef, x)
    plt.plot(x, y_fit, color='red', linewidth=2,
             label=f'y={coef[0]:.3f}x+{coef[1]:.3f}\nr={r:.3f}, p={p:.3f}')

    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(f'{y_col} vs {x_col} (subject-level outlier removed)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

# final images for both indices
plot_correlation(df_clean, 'ERD', 'Attentional index', 'royalblue')
plot_correlation(df_clean, 'ERD', 'Engagement index', 'seagreen')
