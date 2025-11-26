import torch

# ==========================================
# 1. 准备模拟数据 (假装这是 DataLoader 吐出来的数据)
# ==========================================
# 批次1：有3个样本
X1 = torch.randn(3, 10)  # 假装这是图片数据
y1 = torch.tensor([0, 1, 1])  # 真实标签：猫、狗、狗
# 预测概率 (y_hat1)：
# 样本1: [0.8, 0.1, 0.1] -> 预测0 (对)
# 样本2: [0.2, 0.5, 0.3] -> 预测1 (对)
# 样本3: [0.4, 0.1, 0.5] -> 预测2 (错，应该是1)
y_hat1 = torch.tensor([[0.8, 0.1, 0.1],
                       [0.2, 0.5, 0.3],
                       [0.4, 0.1, 0.5]])

# 批次2：有2个样本
X2 = torch.randn(2, 10)
y2 = torch.tensor([2, 0])  # 真实标签：鸡、猫
# 预测概率 (y_hat2)：
# 样本1: [0.1, 0.1, 0.8] -> 预测2 (对)
# 样本2: [0.6, 0.2, 0.2] -> 预测0 (对)
y_hat2 = torch.tensor([[0.1, 0.1, 0.8],
                       [0.6, 0.2, 0.2]])

# 打包成一个列表，模拟 data_iter
fake_data_iter = [(X1, y1), (X2, y2)]


# 一个假的神经网络，只会查表返回我们上面定义好的 y_hat
class FakeNet(torch.nn.Module):
    def forward(self, X):
        if X.shape[0] == 3: return y_hat1
        return y_hat2


net = FakeNet()


# ==========================================
# 2. 请填空 (核心考核部分)
# ==========================================

def my_accuracy(y_hat, y):
    """计算一个批次对了几个"""
    # 第一步：获取概率最大的索引 (0, 1, 2)
    # 提示：沿着行方向(axis=1)
    preds = y_hat.argmax(dim=1)

    # 第二步：比较预测值和真实值 (得到 True/False)
    cmp = (preds == y)

    # 第三步：算出 True 的总数
    # 提示：需要先转 float 再求和，或者直接 sum() 后 item()
    return cmp.sum().item()


def my_evaluate_accuracy(net, data_iter):
    """计算整个数据集的准确率"""

    # 第一步：如果是 PyTorch 模型，开启评估模式
    if isinstance(net, torch.nn.Module):
        net.eval()

    total_correct = 0  # 累计对了多少个
    total_samples = 0  # 累计一共多少个样本

    # 第二步：关闭梯度计算（节省内存）
    with torch.no_grad():
        for X, y in data_iter:
            # 1. 算出模型的预测值（在这个假例子里，net(X) 会返回 y_hat）
            out = net(X)

            # 2. 算出这一批对了几个
            batch_correct = my_accuracy(out, y)

            # 3. 累加正确数
            total_correct += batch_correct

            # 4. 累加样本总数 (y.numel() 返回元素个数)
            total_samples += y.numel()

    # 第三步：返回百分比
    return total_correct / total_samples


# ==========================================
# 3. 运行测试
# ==========================================
acc = my_evaluate_accuracy(net, fake_data_iter)
print(f"最终准确率: {acc}")
# 算一下：批次1对了2个，批次2对了2个。总共5个样本，对了4个。
# 结果应该是 0.8