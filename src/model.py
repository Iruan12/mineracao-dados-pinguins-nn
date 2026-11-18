import torch
import torch.nn as nn

class RedeNeuralPinguins(nn.Module):
    def __init__(self, num_entradas, num_classes=3):
        super(RedeNeuralPinguins, self).__init__()
        self.camada_oculta1 = nn.Linear(num_entradas, 16)
        self.relu = nn.ReLU()
        self.camada_saida = nn.Linear(16, num_classes)

    def forward(self, x):
        out = self.camada_oculta1(x)
        out = self.relu(out)
        out = self.camada_saida(out)
        return out