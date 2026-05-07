import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import keras
from keras.models import Model
from keras.layers import Input, Dense, LayerNormalization, Dropout, GlobalAveragePooling1D
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.regularizers import l2
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import tensorflow as tf

# 忽略警告
warnings.filterwarnings("ignore", message="X does not have valid feature names")

# ================= 1. GPU 配置与检测 =================
print("正在检测 GPU 环境...")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✅ 发现 GPU 设备: {gpus}")
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✅ 显存动态增长已开启")
    except RuntimeError as e:
        print(f"⚠️ 显存设置警告: {e}")
else:
    print("❌ 未发现 GPU 设备，将回退到 CPU 运行。")


# ================= 2. 自定义层定义 =================

class TransformerBlock(keras.layers.Layer):
    """标准 Transformer 块 (GPU 高性能版)"""

    def __init__(self, model_dim, num_heads, ff_dim, dropout=0.1, reg_lambda=0.001):
        super(TransformerBlock, self).__init__()

        # 58维特征需要更多的注意力头来捕捉不同维度的关系
        self.att = keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=model_dim // num_heads,
            kernel_regularizer=l2(reg_lambda),
        )

        self.ffn = keras.Sequential([
            Dense(ff_dim, activation="relu", kernel_regularizer=l2(reg_lambda)),
            Dense(model_dim, kernel_regularizer=l2(reg_lambda)),
        ])

        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)

    def call(self, inputs, training=None):
        attn_output = self.att(inputs, inputs, training=training)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)

        ffn_output = self.ffn(out1, training=training)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)


class PositionEmbedding(keras.layers.Layer):
    """位置嵌入"""

    def __init__(self, maxlen, model_dim):
        super(PositionEmbedding, self).__init__()
        self.pos_emb = self.add_weight(
            shape=(1, maxlen, model_dim),
            initializer="random_normal",
            trainable=True,
            name="position_embedding"
        )

    def call(self, x):
        return x + self.pos_emb


# ================= 3. 模型构建 =================

def create_gpu_model_58d(input_dim, num_classes, model_dim=128, num_heads=8, num_layers=4, ff_dim=256, dropout=0.2,
                         reg_lambda=0.001):
    """
    """
    inputs = Input(shape=(input_dim,))


    x = Dense(model_dim, activation='relu', kernel_regularizer=l2(reg_lambda))(inputs)

    # 2. 增加序列维度 (Batch, 1, Model_Dim)
    x = tf.expand_dims(x, axis=1)

    # 3. 位置嵌入
    x = PositionEmbedding(1, model_dim)(x)

    # 4. Transformer 编码层 (4层深度)
    for _ in range(num_layers):
        x = TransformerBlock(model_dim, num_heads, ff_dim, dropout, reg_lambda)(x)

    # 5. 全局池化
    x = GlobalAveragePooling1D()(x)

    # 6. 分类头
    x = Dense(model_dim // 2, activation='relu', kernel_regularizer=l2(reg_lambda))(x)
    x = Dropout(dropout)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)
    return model


# ================= 4. 主程序 =================

def main():
    print("\n" + "=" * 50)
    print("GPU  Transformer 训练")
    print("=" * 50)

    # 数据路径
    input_csv_path = "filtered_features_all.csv"

    # 1. 加载数据
    try:
        df = pd.read_csv(input_csv_path)
        print(f"✅ 数据加载成功: {df.shape}")
    except FileNotFoundError:
        print(f"❌ 错误：找不到文件 {input_csv_path}")
        return

    # 2. 预处理
    # 自动检测：假设最后一列是标签，其余是特征
    feature_cols = df.shape[1] - 1
    print(f"检测到特征列数: {feature_cols}")

    X = df.iloc[:, :feature_cols].values
    y = df.iloc[:, -1].values

    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42,
                                                      stratify=y_train)

    print(f"训练集: {X_train.shape}, 验证集: {X_val.shape}, 测试集: {X_test.shape}")

    # 3. 创建模型
    model = create_gpu_model_58d(
        input_dim=feature_cols,  # 自动适配输入维度 (58)
        num_classes=len(np.unique(y)),
        model_dim=128,  # 高维特征空间
        num_heads=8,  # 更多注意力头
        num_layers=4,  # 更深网络
        ff_dim=256,  # 更大的前馈网络
        dropout=0.2,
        reg_lambda=0.001
    )

    model.summary()

    # 4. 编译
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # 5. 回调函数
    early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1)

    # 6. 训练
    # GPU 上使用大 Batch Size
    print("\n开始 GPU 训练...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=256,  # 58维特征数据量较大，可以使用更大的 Batch Size
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )

    # 7. 评估与可视化
    print("\n测试集评估...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"测试准确率: {test_acc:.4f}")

    # 预测
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print("\n分类报告:")
    print(classification_report(y_test, y_pred))

    # 绘图
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 混淆矩阵
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.show()

    # 保存
    model.save("gpu_transformer_58d_model.h5")
    print("\n模型已保存为 gpu_transformer_58d_model.h5")


if __name__ == "__main__":
    main()