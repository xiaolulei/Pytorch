import torch
from torch.utils import data
from torch import nn
import matplotlib.pyplot as plt

def generate_data():
    # 把它移到右上角
    x0 = torch.randn(200,2) + torch.tensor([2.0, 2.0])
    label0 = torch.zeros(200)

    # 把它移到左上角
    x1 = torch.randn(200,2) + torch.tensor([-2.0, 2.0])
    label1 = torch.ones(200)

    # 把它移到正下方
    x2 = torch.randn(200,2) + torch.tensor([0.0, -2.0])
    label2 = torch.ones(200) * 2

    X = torch.cat([x0,x1,x2],dim=0)
    Y = torch.cat([label0,label1,label2],dim=0)
    Y = Y.type(torch.LongTensor)

    return X,Y

all_x,all_y = generate_data()

net = nn.Sequential(
    nn.Linear(2,3)
)

loss = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(net.parameters(),lr=0.01)

dataset = data.TensorDataset(all_x,all_y)
dataloader = data.DataLoader(dataset,batch_size=10,shuffle=True)

epochs = 10
print('开始训练……')
for epoch in range(epochs):
    for batch_x,batch_y in dataloader:
        optimizer.zero_grad()
        l = loss(net(batch_x),batch_y)
        l.backward()
        optimizer.step()

    with torch.no_grad():
        epoch_loss = loss(net(all_x),all_y)

    print(f'epoch {epoch+1} loss: {epoch_loss.item()}')

with torch.no_grad():
    plt.figure(figsize=(6, 6))
    pred = net(all_x).argmax(dim=1) # 获取预测类别
    plt.scatter(all_x[:, 0], all_x[:, 1], c=pred, alpha=0.6)
    plt.title("Classification Result")
    plt.show()