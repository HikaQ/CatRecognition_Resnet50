from sys import argv, exit
from os.path import join, abspath, dirname
import torch
from torch import device, load, no_grad
from torch.nn import Sequential, Linear
from torchvision.models import resnet50
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
from PIL import Image

from PyQt6 import QtCore
from PyQt6.QtGui import QImage, QPixmap, QFont
from PyQt6.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog, QMessageBox


# 模型推理线程
class Worker(QtCore.QThread):
    finished = QtCore.pyqtSignal(str)

    def __init__(self, model, transform, device, dic, path):
        super().__init__()
        self.model = model
        self.transform = transform
        self.device = device
        self.dic = dic
        self.path = path

    def run(self):
        try:
            image = Image.open(self.path).convert("RGB")
            img = self.transform(image).to(self.device).unsqueeze(0)

            with no_grad():
                outputs = self.model(img)
                _, predicted = torch.max(outputs, dim=1)
                label = self.dic[predicted.item()]

            self.finished.emit(f"品种: {label}")
        except Exception as e:
            self.finished.emit(f"预测失败: {e}")


# 主窗口
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("猫的分类")
        self.resize(500, 500)
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        self.font = QFont()
        self.font.setBold(True)
        self.font.setPointSize(14)

        # 图片显示区
        self.image_label = QLabel("请上传图片", self.central_widget)
        self.image_label.setFixedSize(500, 350)
        self.image_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        # 结果标签
        self.result_label = QLabel("", self.central_widget)
        self.result_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.result_label.setWordWrap(True)
        self.result_label.setFont(self.font)

        # 上传按钮
        self.upload_button = QPushButton("上传图片", self.central_widget)
        self.upload_button.setStyleSheet("background-color: grey; color: white; font-size: 14px;")
        self.upload_button.clicked.connect(self.load_image)

        layout = QVBoxLayout(self.central_widget)
        layout.addWidget(self.image_label)
        layout.addWidget(self.result_label)
        layout.addWidget(self.upload_button)

        # 类别字典（数字 → 名称）
        self.dic1 = {
            0: '伯曼猫', 1: '俄罗斯蓝猫', 2: '埃及猫', 3: '孟买猫', 4: '孟加拉豹猫',
            5: '布偶猫', 6: '无毛猫', 7: '波斯猫', 8: '缅因猫', 9: '英国短毛猫',
            10: '暹罗猫', 11: '阿比西亚猫'
        }

        # 选择设备
        self.DEVICE = device('cuda' if torch.cuda.is_available() else 'cpu')

        # 加载模型
        self.model = resnet50()
        self.model.fc = Sequential(Linear(2048, 12))
        try:
            self.model.load_state_dict(load(r"model/best_model_1.00.pth", map_location=self.DEVICE))
        except Exception as e:
            QMessageBox.warning(self, "错误", f"模型加载失败：{e}")
        self.model.to(self.DEVICE)
        self.model.eval()

        # 图像预处理
        self.transform = Compose([
            Resize((224, 224)),
            ToTensor(),
            Normalize(mean=[0.4848, 0.4435, 0.4023], std=[0.2744, 0.2688, 0.2757])
        ])

    # 上传图片
    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.jpg *.jpeg)")
        if not file_path:
            return

        # 显示图片
        pixmap = QPixmap(file_path)
        self.image_label.setPixmap(pixmap.scaled(self.image_label.size(), QtCore.Qt.AspectRatioMode.KeepAspectRatio))
        self.result_label.setText("识别中，请稍候...")

        # 启动后台线程进行推理
        self.worker = Worker(self.model, self.transform, self.DEVICE, self.dic1, file_path)
        self.worker.finished.connect(self.show_result)
        self.worker.start()

    def show_result(self, text):
        self.result_label.setText(text)


# 程序入口
if __name__ == "__main__":
    app = QApplication(argv)
    window = MainWindow()
    window.show()
    exit(app.exec())
