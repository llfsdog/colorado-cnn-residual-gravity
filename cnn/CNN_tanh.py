import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 如果输入输出通道数不同，需要1x1卷积进行调整
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x
        
        out = F.tanh(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        out += self.shortcut(residual)  # 添加残差连接
        out = F.tanh(out)
        
        return out

class CNNRegressor(nn.Module):
    def __init__(self, input_size, in_channels, dropout_rate=0.2, hetero=False):
        # hetero=False (default) is the paper network: one output (predicted residual).
        # hetero=True (JSTARS revision, Reviewer 1 c6) adds a second output unit that is
        # the log-variance s = log sigma_ale^2 (Kendall & Gal 2017). Column 0 is always
        # the mean, so callers can use out[:, :1] in both modes.
        super(CNNRegressor, self).__init__()
        self.in_channels = in_channels
        self.hetero = bool(hetero)

        # 第一层保持不变，用于调整输入
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout2d(dropout_rate)

        # 使用残差块替代原来的普通卷积层
        self.res1 = ResidualBlock(16, 32, stride=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout2d(dropout_rate)

        self.res2 = ResidualBlock(32, 64, stride=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout2d(dropout_rate)

        # 计算输出尺寸
        h, w = self._calculate_output_size(input_size, in_channels)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * h * w + 3, 256)
        self.dropout4 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(256, 128)
        self.dropout5 = nn.Dropout(dropout_rate * 0.5)
        self.fc3 = nn.Linear(128, 2 if self.hetero else 1)

    def _calculate_output_size(self, input_size, in_channels):
        test_input = torch.randn(1, in_channels, input_size, input_size)
        x = self.pool1(self.bn1(self.conv1(test_input)))
        x = self.pool2(self.res1(x))
        x = self.pool3(self.res2(x))
        return x.shape[2], x.shape[3]

    def forward(self, x, coords):
        # 第一层卷积
        x = self.pool1(self.bn1(F.tanh(self.conv1(x))))
        x = self.dropout1(x)

        # 残差块1
        x = self.pool2(self.res1(x))
        x = self.dropout2(x)

        # 残差块2
        x = self.pool3(self.res2(x))
        x = self.dropout3(x)

        x = self.flatten(x)
        x = torch.cat([x, coords], dim=1)

        x = F.tanh(self.fc1(x))
        x = self.dropout4(x)
        x = F.tanh(self.fc2(x))
        x = self.dropout5(x)
        x = self.fc3(x)
        return x