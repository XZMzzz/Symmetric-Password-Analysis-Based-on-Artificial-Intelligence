import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# --- 1. 数据加载 ---
print("正在加载数据...")
df = pd.read_csv('filtered_features_all.csv')

# 分离特征和标签
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# 标签编码
le = LabelEncoder()
y = le.fit_transform(y)
num_classes = len(le.classes_)

# 划分数据集 (确保打乱)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 标准化 (表格数据必须做)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(f"训练集形状: {X_train.shape}, 类别数: {num_classes}")


# --- 2. 构建 MLP 模型 ---
def create_mlp(input_dim, num_classes):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),

        # 第一层：大幅升维，让模型有足够的空间去拟合
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),  # 加速收敛
        layers.Dropout(0.3),  # 防止过拟合

        # 第二层
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        # 第三层
        layers.Dense(16, activation='relu'),
        layers.Dropout(0.2),

        # 输出层
        layers.Dense(num_classes, activation='softmax')
    ])
    return model


model = create_mlp(X_train.shape[1], num_classes)

# --- 3. 编译 ---
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
model.compile(
    optimizer=optimizer,
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# --- 4. 处理类别不平衡 ---
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = dict(enumerate(class_weights))
print(f"类别权重: {class_weight_dict}")

# --- 5. 训练 ---
early_stopping = callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=20,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    class_weight=class_weight_dict,
    callbacks=[early_stopping],
    verbose=1
)

# --- 6. 评估 ---
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n最终测试集准确率: {test_acc:.4f}")

# 预测与报告
y_pred = np.argmax(model.predict(X_test), axis=1)
print("\n分类报告:")
target_names = [str(cls) for cls in le.classes_]
print(classification_report(y_test, y_pred, target_names=target_names))

# 绘图
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Val')
plt.legend()
plt.title("Accuracy")
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Val')
plt.legend()
plt.title("Loss")
plt.show()