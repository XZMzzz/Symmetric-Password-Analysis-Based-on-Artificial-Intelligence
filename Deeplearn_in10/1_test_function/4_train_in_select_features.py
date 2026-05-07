import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import time
import warnings

# 忽略 FutureWarning
warnings.filterwarnings("ignore", category=FutureWarning)

# --- 配置参数 ---
CSV_PATH = 'filtered_features_all.csv'
LABEL_COLUMN_NAME = 'label'  # 修改为你的标签列名

# 训练参数
BATCH_SIZE = 64  # 如果没有 GPU，64 比较稳妥
LEARNING_RATE = 1e-3
NUM_EPOCHS = 100

# 模型参数 (针对 16 个特征优化)
EMBED_DIM = 32  # 嵌入维度 (建议设为 32 或 64，不要太大)
NUM_HEADS = 4
NUM_LAYERS = 2  # 层数减少，防止过拟合
DROPOUT = 0.1

# --- 1. 数据加载 ---
print("--- 1. 加载数据 ---")
df = pd.read_csv(CSV_PATH)
X = df.drop(columns=[LABEL_COLUMN_NAME]).values.astype(np.float32)
y = df[LABEL_COLUMN_NAME].values

le = LabelEncoder()
y_encoded = le.fit_transform(y)
num_classes = len(le.classes_)

# 转换为 Tensor
X_tensor = torch.FloatTensor(X)
y_tensor = torch.LongTensor(y_encoded)

# 划分数据集
train_dataset, val_dataset = train_test_split(
    list(zip(X_tensor, y_tensor)), test_size=0.2, random_state=42, stratify=y_encoded
)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

input_dim = X.shape[1]  # 特征数量 (16)
print(f"特征数量: {input_dim}, 类别数: {num_classes}")


# --- 2. 修复后的模型定义 ---
class FixedTransformer(nn.Module):
    def __init__(self, num_features, num_classes, embed_dim, num_heads, num_layers, dropout):
        super(FixedTransformer, self).__init__()

        self.num_features = num_features
        self.embed_dim = embed_dim

        # 1. 特征嵌入层 (每个特征一个 Linear 层)
        self.feature_embeddings = nn.ModuleList([
            nn.Linear(1, embed_dim) for _ in range(num_features)
        ])

        # 2. 位置编码 (修复核心：形状必须是 (1, num_features, embed_dim))
        # 使用 nn.Parameter 让模型自己学习位置信息
        self.pos_encoding = nn.Parameter(torch.randn(1, num_features, embed_dim) * 0.1)

        # 3. Transformer 编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 4. 分类头
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim * num_features),
            nn.Linear(embed_dim * num_features, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x shape: (Batch, num_features)
        batch_size = x.shape[0]

        # 1. 特征嵌入
        embedded_features = []
        for i, embed_layer in enumerate(self.feature_embeddings):
            feature = x[:, i].unsqueeze(1)  # (Batch, 1)
            embedded = embed_layer(feature)  # (Batch, 1, embed_dim)
            embedded_features.append(embedded)

        x = torch.cat(embedded_features, dim=1)  # (Batch, num_features, embed_dim)

        # 2. 添加位置编码 (这里不会再报错了，因为维度完全匹配)
        x = x + self.pos_encoding

        # 3. Transformer
        x = self.transformer_encoder(x)

        # 4. 分类
        x = x.view(batch_size, -1)
        logits = self.classifier(x)

        return logits


# 实例化模型
model = FixedTransformer(input_dim, num_classes, EMBED_DIM, NUM_HEADS, NUM_LAYERS, DROPOUT)

# --- 3. 设备设置 (自动检测 GPU/CPU) ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")
model.to(device)

# 混合精度设置 (仅在 GPU 可用时启用)
use_amp = torch.cuda.is_available()
scaler = torch.amp.GradScaler('cuda') if use_amp else None
autocast_fn = torch.amp.autocast('cuda') if use_amp else torch.cpu.amp.autocast('cpu')

# --- 4. 训练 ---
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

print(f"\n--- 开始训练 (使用 {'GPU + 混合精度' if use_amp else 'CPU'}) ---")

for epoch in range(NUM_EPOCHS):
    model.train()
    total_loss = 0

    for batch_features, batch_labels in train_loader:
        batch_features = batch_features.to(device)
        batch_labels = batch_labels.to(device)

        optimizer.zero_grad()

        # 前向传播 (根据设备决定是否使用混合精度)
        if use_amp:
            with autocast_fn:
                outputs = model(batch_features)
                loss = criterion(outputs, batch_labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(batch_features)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item()

    # 简单的验证逻辑
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_features, batch_labels in val_loader:
            batch_features, batch_labels = batch_features.to(device), batch_labels.to(device)
            outputs = model(batch_features)
            _, predicted = torch.max(outputs.data, 1)
            total += batch_labels.size(0)
            correct += (predicted == batch_labels).sum().item()

    val_acc = 100 * correct / total
    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch + 1}/{NUM_EPOCHS}], Loss: {total_loss / len(train_loader):.4f}, Val Acc: {val_acc:.2f}%')

print("训练完成！")