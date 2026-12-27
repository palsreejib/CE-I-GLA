"""Res1dNet31 from PANNs: a 1D ResNet that listens to the raw waveform. No spectrogram is made anywhere.

    from res1dnet31 import res1dnet31, load_audio
    model = res1dnet31(weights="data/pretrained/panns/Res1dNet31_mAP=0.365.pth")

Network copied from https://github.com/qiuqiangkong/audioset_tagging_cnn (pytorch/models.py).
Copyright (c) 2018-2020 Qiuqiang Kong, MIT License (full text at the end of this file).
Weights: https://zenodo.org/record/3987831, CC BY 4.0.

Our changes:
    - the audio is resampled from 22050 to 32000 Hz inside the model, because PANNs learned at 32000 Hz
    - forward() returns plain class scores, so it works with nn.CrossEntropyLoss and train_step
    - forward() is split into extract() (the listening part) and classify() (the last layers)
"""
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torch import nn


def load_audio(path):
    """One wav file -> 1D tensor, values between -1 and 1."""
    audio, _ = sf.read(str(path), dtype="float32")
    return torch.from_numpy(audio)


class BasicBlock1d(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.stride = stride
        self.conv1 = nn.Conv1d(inplanes, planes, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(planes, planes, kernel_size=3, padding=2, dilation=2, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = F.max_pool1d(x, kernel_size=self.stride) if self.stride != 1 else x
        out = self.relu(self.bn1(self.conv1(out)))
        out = F.dropout(out, p=0.1, training=self.training)
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(identity)
        return self.relu(out + identity)


class ResNet1d(nn.Module):
    def __init__(self):
        super().__init__()
        self.inplanes = 64
        self.layer1 = self._make_layer(64, stride=1)
        self.layer2 = self._make_layer(128, stride=4)
        self.layer3 = self._make_layer(256, stride=4)
        self.layer4 = self._make_layer(512, stride=4)
        self.layer5 = self._make_layer(1024, stride=4)
        self.layer6 = self._make_layer(1024, stride=4)
        self.layer7 = self._make_layer(2048, stride=4)

    def _make_layer(self, planes, stride):
        downsample = None
        if stride != 1:
            downsample = nn.Sequential(nn.AvgPool1d(kernel_size=stride),
                                       nn.Conv1d(self.inplanes, planes, kernel_size=1, bias=False),
                                       nn.BatchNorm1d(planes))
        first = BasicBlock1d(self.inplanes, planes, stride, downsample)
        self.inplanes = planes
        return nn.Sequential(first, BasicBlock1d(planes, planes))

    def forward(self, x):
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4, self.layer5, self.layer6, self.layer7):
            x = layer(x)
        return x


class Res1dNet31(nn.Module):
    def __init__(self, num_classes=527, sample_rate=22050):
        super().__init__()
        self.resample = torchaudio.transforms.Resample(sample_rate, 32000)
        self.conv0 = nn.Conv1d(1, 64, kernel_size=11, stride=5, padding=5, bias=False)
        self.bn0 = nn.BatchNorm1d(64)
        self.resnet = ResNet1d()
        self.fc1 = nn.Linear(2048, 2048)
        self.fc_audioset = nn.Linear(2048, num_classes)      # the final head, same role as model.fc in ResNet152

    def extract(self, x):
        """(batch, samples) -> (batch, 2048): what the network hears in the whole clip."""
        x = self.resample(x)[:, None, :]
        x = self.resnet(self.bn0(self.conv0(x)))
        return x.max(dim=2).values + x.mean(dim=2)

    def classify(self, x):
        x = F.dropout(x, p=0.5, training=self.training)
        return self.fc_audioset(F.relu(self.fc1(x)))

    def forward(self, x):
        return self.classify(self.extract(x))


def res1dnet31(weights=None):
    """weights: path of the PANNs file, or None for a network that has learned nothing."""
    model = Res1dNet31()
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=True)["model"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected and all(k.startswith("resample") for k in missing), (missing, unexpected)
    return model


LICENSE = """
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
