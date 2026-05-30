import pandas as pd
import os
from pathlib import Path
from sklearn.preprocessing import scale
from clustergram import Clustergram
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / 'data'

# folder_names = ["embeddings_files_new"]
# folder_path = DATA_DIR

# for folder_name in folder_names:
#     target_path = folder_path + folder_name
#     file_names = os.listdir(target_path)
#     for file_name in file_names:
#         target = target_path + "\\" + file_name
#         df = pd.read_csv(target)
#         columns = df.columns
#         target_col = [col for col in columns if 'OA' not in col]
#         df = scale(df[target_col])
#         cgram = Clustergram(range(1, 9))
#         cgram.fit(df)
#         cgram.plot()
#         name = target_path + "\\" + "clustergrame" + "_" + file_name + ".png"
#         plt.savefig(name)

folder_names = 'embeddings_no_boxcox_files'
folder_path = DATA_DIR

filename = 'embeddings_2021_noboxcoxMLPEncoderGraphTransformerDecoder.csv'
original_file_name = '2021_census_combined_percent_reordered 3.csv'
target_file = folder_path / folder_names / filename
original_file = folder_path / original_file_name

df_original = pd.read_csv(original_file)
colunm_names = ["OA", "Africa", "Bangladeshi", "Chinese", "Indian", "Pakistani", "Other Asian", "Black", "Mixed/multiple ethnic groups", "White", "Occupancy rating (rooms) of +1 or more", "Occupancy rating (rooms) of -1 or less", "Owned or Shared ownership", "Social rented", "Private rented", "9. Elementary occupations", "Economically active (excluding full-time students): Unemployed"]
df_original = df_original[colunm_names]
df_original.rename(columns={'Mixed/multiple ethnic groups': 'Mixed'}, inplace=True)
df_original.rename(columns={'Occupancy rating (rooms) of +1 or more': 'Occupancy +1/more'}, inplace=True)
df_original.rename(columns={'Occupancy rating (rooms) of -1 or less': 'Occupancy -1/less'}, inplace=True)
df_original.rename(columns={'Economically active (excluding full-time students): Unemployed': 'Unemployed'}, inplace=True)


df_target = pd.read_csv(target_file)

kmeans = KMeans(n_clusters=8, random_state=0)
df_target['Cluster'] = kmeans.fit_predict(df_target.iloc[:, :-1])

df_all = pd.merge(df_target, df_original, on='OA', how='outer')
df_only_me_results = df_all[["OA", "Cluster", "Africa", "Bangladeshi", "Chinese", "Indian", "Pakistani", "Other Asian", "Black", "Mixed", "White", "Occupancy +1/more", "Occupancy -1/less", "Owned or Shared ownership", "Social rented", "Private rented", "9. Elementary occupations", "Unemployed"]]
cluster_index = [0,1,2,3,4,5,6,7]
for ind in cluster_index:
    chart_title = "cluster_" + str(ind)
    cluster_rows = df_only_me_results[df_only_me_results['Cluster'] == ind]
    column_mean = cluster_rows.iloc[:, 3:-8].mean()*100
    column_mean.plot(kind='bar', title=chart_title)
    plt.xlabel('Columns')
    plt.ylabel('Mean Value')
    plt.xticks(rotation=45)
    plt.tight_layout()
    for i in range(len(column_mean)): 
        plt.text(i, column_mean[i], f'{column_mean[i]:.2f}%', ha='center', va='bottom')
    plt.savefig(folder_path / f'cluster_{ind}.png')
    plt.close()

result = pd.DataFrame()
for ind in cluster_index:
    chart_title = "cluster_" + str(ind) + "_occupancy_rating"
    cluster_rows = df_only_me_results[df_only_me_results['Cluster'] == ind]
    column_mean = cluster_rows.iloc[:, -7:].mean()*100
    column_mean["cluster_inx"] = ind
    column_mean.plot(kind='bar', title=chart_title)
    result = pd.concat([result, column_mean], axis=1)
    plt.xlabel('Columns')
    plt.ylabel('Mean Value')
    plt.xticks(rotation=45)
    plt.tight_layout()
    for i in range(len(column_mean)): 
        plt.text(i, column_mean[i], f'{column_mean[i]:.2f}%', ha='center', va='bottom')
    plt.savefig(folder_path / f'cluster_{ind}_occupancy_rating.png')
    plt.close()

result.to_csv("results.csv")








