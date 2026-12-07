import pandas as pd


file_path = "representative_mixed_sample_Q100.csv"
df = pd.read_csv(file_path)


q_columns = [col for col in df.columns if col.replace('.', '', 1).isdigit()]
meta_columns = ['mw', 'dmax', 'Rg']

# 使用 melt 将表格从宽格式转换为长格式
df_long = df.melt(
    id_vars=meta_columns,
    value_vars=q_columns,
    var_name='Q',
    value_name='y'
)


df_long['Q'] = df_long['Q'].astype(float)


output_path = "mixed_sample_long_format.csv"
df_long.to_csv(output_path, index=False)