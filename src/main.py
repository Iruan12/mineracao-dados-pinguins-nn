import torch

from preprocessing import carregar_e_preparar_dados
from model import RedeNeuralPinguins
from train import treinar_modelo, avaliar_e_salvar_graficos


def main():
    torch.manual_seed(42)

    # 1. Carregar e Pré-processar Dados
    dados, mapeamento_especies, num_entradas = carregar_e_preparar_dados()

    # 2. Instanciar o Modelo
    modelo = RedeNeuralPinguins(num_entradas=num_entradas, num_classes=3)

    # 3. Treinar o Modelo
    hist_treino, hist_val = treinar_modelo(modelo, dados, epocas=100, lr=0.01)

    # 4. Avaliar no Teste e Gerar Gráficos
    avaliar_e_salvar_graficos(modelo, dados, mapeamento_especies, hist_treino, hist_val)

if __name__ == "__main__":
    main()