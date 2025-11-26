import torch
import torch.nn as nn
import torch.optim as optim

# 假设我们有一个简单的模型、损失函数和优化器
model = nn.Linear(10, 1)  # 简单的线性模型
criterion = nn.MSELoss()  # 均方误差损失
optimizer = optim.SGD(model.parameters(), lr=0.01)  # SGD优化器

# 模拟训练数据
inputs = torch.randn(32, 10)  # batch_size=32, input_dim=10
labels = torch.randn(32, 1)  # 目标值

# 训练模式
model.train()

# 单个训练步骤
for epoch in range(100):  # 训练100个epoch
    # 1. 梯度清零
    optimizer.zero_grad()

    # 2. 前向传播：计算模型输出
    outputs = model(inputs)

    # 3. 计算损失
    loss = criterion(outputs, labels)

    # 4. 反向传播：计算梯度
    loss.backward()

    # 5. 参数更新
    optimizer.step()

    # 打印损失
    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch + 1}/100], Loss: {loss.item():.4f}')

# 评估阶段
model.eval()  # 切换到评估模式
with torch.no_grad():  # 禁用梯度计算
    test_outputs = model(inputs)
    test_loss = criterion(test_outputs, labels)
    print(f'Test Loss: {test_loss.item():.4f}')