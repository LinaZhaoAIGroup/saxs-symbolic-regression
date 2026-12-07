
import pandas as pd
import numpy as np


file_path = "representative_mixed_sample.csv"
df = pd.read_csv(file_path)


q_column_names_old = [col for col in df.columns if col.isdigit() and 0 <= int(col) <= 499]


q_values = np.linspace(0.039, 0.3, 500)
q_column_names_new = [f"{q:.5f}" for q in q_values]


rename_dict = dict(zip(q_column_names_old, q_column_names_new))
df_renamed = df.rename(columns=rename_dict)

# 重新选择更新后的 Q 值列名（100个等间隔）
q_column_names_selected = q_column_names_new[::5]  # 每隔5个取一个，共100列
meta_columns = [col for col in df_renamed.columns if col not in q_column_names_new]
df_reduced = df_renamed[meta_columns + q_column_names_selected]


df_reduced_preview = df_reduced.head()


output_path = "representative_mixed_sample_Q100.csv"
df_reduced.to_csv(output_path, index=False)