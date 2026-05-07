import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.feature_selection import (
    VarianceThreshold, SelectKBest, f_classif, mutual_info_classif,
    RFE, SelectFromModel
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import seaborn as sns

# --- 你需要根据实际情况调整的路径 ---
INPUT_CSV_PATH = 'encrypted_data_enhanced_features.csv'  # 你的特征文件
LABEL_COLUMN_NAME = 'label'  # 你的标签列名
OUTPUT_TRAIN_CSV = 'filtered_features_train.csv'  # 输出训练集CSV
OUTPUT_TEST_CSV = 'filtered_features_test.csv'  # 输出测试集CSV
# --- 你需要根据实际情况调整的路径 ---

# --- 1. 数据加载与预处理 ---
print("--- 1. 加载与预处理数据 ---")
df = pd.read_csv(INPUT_CSV_PATH)

# 检查原始数据中的缺失值
print(f"原始数据中缺失值总数: {df.isnull().sum().sum()}")

# 分离特征和标签
X = df.drop(columns=[LABEL_COLUMN_NAME])
y = df[LABEL_COLUMN_NAME]

# 检查特征中的缺失值
nan_counts = X.isnull().sum()
print(f"特征数据中各列缺失值统计 (非零): \n{nan_counts[nan_counts > 0]}")

# 编码标签 (将字符串转换为数字)
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"数据集形状: {X.shape}")
print(f"标签种类: {le.classes_}")

# 数据分割
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

# --- 2. 处理缺失值 (关键修复步骤) ---
print("\n--- 2. 处理缺失值 ---")
# 创建一个 imputer，用均值填充 NaN
imputer = SimpleImputer(strategy='mean')

# 对训练集进行拟合并变换
X_train_imputed = imputer.fit_transform(X_train)
# 对测试集进行变换（使用训练集的参数）
X_test_imputed = imputer.transform(X_test)

# 再次检查是否还有 NaN
print(f"处理后训练集缺失值: {pd.DataFrame(X_train_imputed).isnull().sum().sum()}")
print(f"处理后测试集缺失值: {pd.DataFrame(X_test_imputed).isnull().sum().sum()}")

# 标准化特征 (在处理完缺失值后)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)
print(f"特征已标准化。")

# --- 3. 第一轮筛选：初步清洗 (Filter) ---
print("\n--- 3. 第一轮筛选：初步清洗 ---")

# 3a. 移除常量和低方差特征
print("3a. 移除低方差特征...")
vt = VarianceThreshold(threshold=0.001)
X_train_vt = vt.fit_transform(X_train_scaled)
X_test_vt = vt.transform(X_test_scaled)
removed_by_vt = np.sum(~vt.get_support())
print(f"  - 移除低方差特征数量: {removed_by_vt}")

# 获取经过方差筛选后的特征名
feature_names_after_vt = X.columns[vt.get_support()]

# 3b. 单变量统计检验 (ANOVA F-test)
print("3b. ANOVA F-test 筛选...")
selector_f = SelectKBest(score_func=f_classif, k='all')
selector_f.fit(X_train_vt, y_train)
f_scores = selector_f.scores_

# 3c. 单变量统计检验 (互信息 Mutual Information)
print("3c. 互信息 (MI) 筛选...")
mi_scores = mutual_info_classif(X_train_vt, y_train, random_state=42)

# 3d. 综合评分 (例如，取平均值或乘积)
combined_scores = (f_scores + mi_scores) / 2

# --- 关键修改：降低第一轮筛选的严格程度 ---
top_n_percent_first_round = 0.8  # 保留前80%的特征
num_features_to_keep_first_round = int(top_n_percent_first_round * len(combined_scores))

sorted_indices = np.argsort(combined_scores)[::-1]
threshold_index = num_features_to_keep_first_round - 1
threshold_combined = combined_scores[sorted_indices[threshold_index]]

mask_combined = combined_scores >= threshold_combined

X_train_combined = X_train_vt[:, mask_combined]
X_test_combined = X_test_vt[:, mask_combined]
print(f"  - 基于 F-test 和 MI 综合评分保留前 {top_n_percent_first_round * 100}% 特征: {X_train_combined.shape[1]}")

feature_names_round1 = feature_names_after_vt[mask_combined]
print(f"  - 第一轮筛选后保留的特征数: {len(feature_names_round1)}")

# --- 4. 第二轮筛选：模型嵌入 (Embedded) ---
print("\n--- 4. 第二轮筛选：模型嵌入 ---")

X_train_emb = X_train_combined
X_test_emb = X_test_combined
feature_names_round2 = feature_names_round1

if X_train_combined.shape[1] > 1:
    print("4a. 使用随机森林获取特征重要性...")
    rf_for_sf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_for_sf.fit(X_train_combined, y_train)

    importances = rf_for_sf.feature_importances_

    top_n_percent_second_round = 0.7
    desired_num_features = int(top_n_percent_second_round * len(importances))
    min_features_second_round = 5
    num_features_to_keep = max(min_features_second_round, desired_num_features)
    print(
        f"  - 根据 RF 重要性，计划保留前 {num_features_to_keep} 个特征 (原计划 {desired_num_features}, 最低保证 {min_features_second_round})")

    indices_top_importances = np.argsort(importances)[::-1][:num_features_to_keep]

    X_train_rf = X_train_combined[:, indices_top_importances]
    X_test_rf = X_test_combined[:, indices_top_importances]
    print(f"  - 基于 RF 重要性保留特征数: {X_train_rf.shape[1]}")

    X_train_emb = X_train_rf
    X_test_emb = X_test_rf
    feature_names_round2 = feature_names_round1[indices_top_importances]
else:
    print("  - 警告: 第一轮筛选后特征数 <= 1，跳过随机森林筛选。")

print(f"  - 第二轮筛选后保留的特征数: {len(feature_names_round2)}")

# --- 5. 第三轮筛选：包装法 (Wrapper) ---
print("\n--- 5. 第三轮筛选：包装法 ---")

X_train_final = X_train_emb
X_test_final = X_test_emb
feature_names_rfe = feature_names_round2
rfe_performed = False

if X_train_emb.shape[1] > 1:
    print("5a. RFE (递归特征消除)...")
    target_final_features = 15
    final_num_features = min(target_final_features, X_train_emb.shape[1])
    print(
        f"  - RFE 将选择 {final_num_features} 个特征 (目标 {target_final_features}, 最多不超过当前 {X_train_emb.shape[1]} 个)")

    rfe = RFE(estimator=RandomForestClassifier(n_estimators=50, random_state=42),
              n_features_to_select=final_num_features)
    rfe.fit(X_train_emb, y_train)

    X_train_final = rfe.transform(X_train_emb)
    X_test_final = rfe.transform(X_test_emb)
    print(f"  - RFE 最终保留特征数: {X_train_final.shape[1]}")

    feature_names_rfe = feature_names_round2[rfe.support_]
    print(f"  - RFE 选择的特征名: {list(feature_names_rfe)}")

    rfe_performed = True

    print("\n--- 6. 模型性能评估 (基于 RFE 结果) ---")
    models = {
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "LogisticRegression": LogisticRegression(random_state=42),
        "SVM": SVC(random_state=42)
    }

    for name, model in models.items():
        pipe = Pipeline([('classifier', model)])
        pipe.fit(X_train_final, y_train)
        acc = pipe.score(X_test_final, y_test)
        print(f"  - {name} 在 RFE 最终特征集上的准确率: {acc:.4f}")

else:
    print("  - 警告: 第二轮筛选后特征数 <= 1，跳过 RFE。使用第二轮筛选结果进行评估。")

    print("\n--- 6. 模型性能评估 (基于第二轮筛选结果) ---")
    models = {
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "LogisticRegression": LogisticRegression(random_state=42),
        "SVM": SVC(random_state=42)
    }

    for name, model in models.items():
        pipe = Pipeline([('classifier', model)])
        pipe.fit(X_train_final, y_train)
        acc = pipe.score(X_test_final, y_test)
        print(f"  - {name} 在第二轮筛选特征集上的准确率: {acc:.4f}")

# --- 7. 一致性验证 (可选) ---
print("\n--- 7. 一致性验证 (使用 SelectFromModel) ---")
if X_train_emb.shape[1] > 1:
    sfm = SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=42), prefit=True)
    rf_sfm = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_sfm.fit(X_train_emb, y_train)
    sfm.set_params(estimator=rf_sfm)
    sfm.fit(X_train_emb, y_train)

    X_train_sfm = sfm.transform(X_train_emb)
    X_test_sfm = sfm.transform(X_test_emb)
    print(f"  - SelectFromModel 保留特征数: {X_train_sfm.shape[1]}")

    pipe_sfm = Pipeline([('classifier', RandomForestClassifier(random_state=42))])
    pipe_sfm.fit(X_train_sfm, y_train)
    acc_sfm = pipe_sfm.score(X_test_sfm, y_test)
    print(f"  - RandomForest 在 SFM 特征集上的准确率: {acc_sfm:.4f}")
else:
    print("  - 警告: 特征数 <= 1，跳过 SelectFromModel。")

# --- 8. 结果汇总与可视化 ---
print("\n--- 8. 最终结果汇总 ---")
print(f"原始特征数: {X.shape[1]}")
print(f"第一轮筛选后: {len(feature_names_round1)}")
print(f"第二轮筛选后: {len(feature_names_round2)}")
print(f"RFE 是否执行: {rfe_performed}")
print(f"最终选定特征数: {len(feature_names_rfe)}")
print(f"最终选定特征: {list(feature_names_rfe)}")

print("\n--- 9. 特征重要性可视化 (最终模型) ---")
final_rf = RandomForestClassifier(n_estimators=100, random_state=42)
final_rf.fit(X_train_final, y_train)

if X_train_final.shape[1] > 0:
    plt.figure(figsize=(12, 6))
    sorted_idx = np.argsort(final_rf.feature_importances_)[::-1]
    plt.bar(range(len(sorted_idx)), final_rf.feature_importances_[sorted_idx])
    plt.xticks(range(len(sorted_idx)), [feature_names_rfe[i] for i in sorted_idx], rotation=45, ha="right")
    plt.title("最终特征的重要性 (基于最终 RandomForest)")
    plt.tight_layout()
    plt.show()
else:
    print("  - 没有特征用于可视化。")

print("\n--- 10. 相关性热力图 (最终特征) ---")
if X_train_final.shape[1] > 1:
    df_final_features = pd.DataFrame(X_train_final, columns=feature_names_rfe)
    corr_matrix = df_final_features.corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', center=0)
    plt.title("最终特征间的相关性热力图")
    plt.tight_layout()
    plt.show()
elif X_train_final.shape[1] == 1:
    print("  - 只有一个特征，无法生成相关性热力图。")
else:
    print("  - 没有特征，无法生成相关性热力图。")

# --- 11. 保存最终特征数据集 ---
print("\n--- 11. 保存最终特征数据集 ---")

# 创建包含最终特征和对应标签的DataFrame
df_train_final = pd.DataFrame(X_train_final, columns=feature_names_rfe)
df_train_final[LABEL_COLUMN_NAME] = y_train  # 添加回原始标签列名

df_test_final = pd.DataFrame(X_test_final, columns=feature_names_rfe)
df_test_final[LABEL_COLUMN_NAME] = y_test

# 保存到CSV文件
df_train_final.to_csv(OUTPUT_TRAIN_CSV, index=False)
df_test_final.to_csv(OUTPUT_TEST_CSV, index=False)

print(f"  - 训练集最终特征已保存至: {OUTPUT_TRAIN_CSV}")
print(f"  - 测试集最终特征已保存至: {OUTPUT_TEST_CSV}")
print(f"  - 训练集形状: {df_train_final.shape}")
print(f"  - 测试集形状: {df_test_final.shape}")

print("\n全面特征筛选流程结束。")
print("最终的特征子集已确定并保存，可用于后续的深度学习模型训练。")