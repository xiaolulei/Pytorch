import numpy as np
import torch
import torch.nn as nn

# 目标: y = 2x^2 - 3x + 5 + 噪声

def generate_data():
    torch.manual_seed(42)  # 固定随机种子以便复现
    test_data = (torch.rand(50, 1) - 0.5) * 2

    feature_list = [test_data]  # x^1
    for i in range(2, 11):
        cat_data = test_data ** i
        feature_list.append(cat_data)

    x = torch.cat(feature_list, dim=1)

    # 对应多项式各项系数: x^1系数为-3, x^2系数为2, 其他为0
    w = torch.tensor([-3, 2, 0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.float32)

    # 1. 计算基础值
    y_val = torch.sum(x * w, dim=1)

    # 2. 加上偏置 5
    y_val = y_val + 5

    # 3. 加上噪声 (比如标准差为0.1的噪声)
    noise = torch.randn(50) * 0.1
    y_label = y_val + noise

    return x, y_label.reshape(-1, 1)


x, y_label = generate_data()


def train_experiment(features, labels):
    input_dim = features.shape[1]
    net = nn.Linear(input_dim, 1, bias=True)

    # 如果数据量较大或特征值较大，可能需要调小学习率，或者增加epoch
    optimizer = torch.optim.SGD(net.parameters(), lr=0.05)
    loss_fn = nn.MSELoss()

    for epoch in range(1000):  # 稍微增加训练轮数
        prediction = net(features)
        l = loss_fn(prediction, labels)

        optimizer.zero_grad()
        l.backward()
        optimizer.step()

        if epoch % 200 == 0:
            print(f"Epoch {epoch}, Loss: {l.item():.4f}")

    print("-" * 30)
    print("训练结果:")
    # 理论值应接近: [-3, 2, 0, ...]
    print(f'Fake权重 (Weight): {net.weight.data.numpy().round(2)}')
    # 理论值应接近: [5]
    print(f'偏置 (Bias): {net.bias.data.numpy().round(2)}')

print("-" * 30)
print('全参数情况:')
train_experiment(x, y_label)
print("-" * 30)
print('参数复杂度与函数复杂度相近:')
train_experiment(x[:,0:2], y_label)
print("-" * 30)
print('参数较少情况：:')
train_experiment(x[:,0:1], y_label)
print("-" * 30)
print(f'真正权重 (Weight):[-3, 2, 0, 0, 0, 0, 0, 0, 0, 0]')