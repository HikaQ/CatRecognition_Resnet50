import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import transforms
from torch.utils.data import WeightedRandomSampler, random_split
from tqdm import tqdm
from collections import Counter
from sklearn.metrics import accuracy_score, recall_score, f1_score
import matplotlib
matplotlib.use('Agg')  # 防止 FigureCanvasInterAgg 报错
import matplotlib.pyplot as plt
from PIL import Image

# 训练函数
def train(model, device, dataset, optimizer, epoch, criterion):
    model.train()
    correct, total = 0, 0
    loop = tqdm(dataset, desc=f"Train {epoch}", leave=False)
    for x, y in loop:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        pred = output.max(1, keepdim=True)[1]
        correct += pred.eq(y.view_as(pred)).sum().item()
        total += y.size(0)
        loop.set_postfix(loss=f"{loss.item():.3f}", acc=f"{100.*correct/total:.2f}%")
    acc = 100. * correct / total
    tqdm.write(f"第 {epoch} 轮训练准确率：{acc:.2f}%")
    return acc

# 验证函数
def validate(model, device, dataset):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in dataset:
            x, y = x.to(device), y.to(device)
            output = model(x)
            pred = output.max(1, keepdim=True)[1]
            y_true.extend(y.cpu().numpy())
            y_pred.extend(pred.cpu().numpy())
    accuracy = accuracy_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')
    tqdm.write(f"验证集: Acc={accuracy*100:.2f}%, Recall={recall*100:.2f}%, F1={f1*100:.2f}%")
    tqdm.write("-" * 50)
    return accuracy, recall, f1

# 绘制指标曲线
def plot_metrics(metrics, epochs):
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for i, metric in enumerate(['Accuracy', 'Recall', 'F1 Score']):
        ax[i].plot(range(1, epochs + 1), metrics[metric], marker='o')
        ax[i].set_title(f'{metric} over Epochs')
        ax[i].set_xlabel('Epoch')
        ax[i].set_ylabel(metric)
        ax[i].grid(True)
    plt.tight_layout()
    plt.savefig('metrics.png')
    plt.close(fig)

# 主程序入口
if __name__ == "__main__":
    # 检查 GPU 状态
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("使用 CPU")
    except Exception as e:
        print(f"CUDA 初始化失败，切换到 CPU 模式: {e}")
        device = torch.device('cpu')

    lr = 1e-4
    epochs = 20
    batch_size = 24
    train_root = "img"
    os.makedirs("model", exist_ok=True)

    # 数据增强
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(244, scale=(0.6, 1.0), ratio=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.5, contrast=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4848, 0.4435, 0.4023],
                             std=[0.2744, 0.2688, 0.2757])
    ])

    # 加载数据集
    all_data = torchvision.datasets.ImageFolder(root=train_root, transform=train_transform)
    class_counts = Counter(all_data.targets)
    weights = [1.0 / class_counts[t] for t in all_data.targets]

    # 划分训练/验证集
    train_size = int(0.8 * len(all_data))
    val_size = len(all_data) - train_size
    train_dataset, val_dataset = random_split(all_data, [train_size, val_size])

    # 子集权重采样器
    train_targets = [all_data.targets[i] for i in train_dataset.indices]
    class_counts = Counter(train_targets)
    train_weights = [1.0 / class_counts[t] for t in train_targets]
    train_sampler = WeightedRandomSampler(train_weights, len(train_weights), replacement=True)

    train_data = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler)
    valid_data = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size)

    # 模型定义
    model = torchvision.models.resnet50(pretrained=True)
    for param in model.parameters():
        param.requires_grad = False  # 冻结特征层
    model.fc = nn.Linear(2048, 12)
    model = model.to(device)

    optimizer = optim.Adam(model.fc.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_accuracy = 0.0
    metrics = {'Accuracy': [], 'Recall': [], 'F1 Score': []}

    # 训练循环
    for epoch in range(1, epochs + 1):
        train_acc = train(model, device, train_data, optimizer, epoch, criterion)
        acc, rec, f1 = validate(model, device, valid_data)

        metrics['Accuracy'].append(acc)
        metrics['Recall'].append(rec)
        metrics['F1 Score'].append(f1)

        if acc > best_accuracy:
            best_accuracy = acc
            torch.save(model.state_dict(), f"model/best_model_{best_accuracy:.2f}.pth")
            tqdm.write(f"新最佳模型已保存！(Acc={best_accuracy*100:.2f}%)")

    plot_metrics(metrics, epochs)
    print("训练完成，指标曲线已保存到 metrics.png")
