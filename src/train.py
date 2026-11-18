import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

def treinar_modelo(modelo, dados, epocas=100, lr=0.01):
    X_train_t, y_train_t, X_val_t, y_val_t, _, _ = dados
    
    criterio = nn.CrossEntropyLoss()
    otimizador = optim.Adam(modelo.parameters(), lr=lr)

    historico_loss_treino = []
    historico_loss_val = []

    print("\n🚀 Iniciando Treinamento...")
    for epoca in range(epocas):
        modelo.train()
        otimizador.zero_grad()
        saidas = modelo(X_train_t)
        loss_treino = criterio(saidas, y_train_t)
        loss_treino.backward()
        otimizador.step()

        modelo.eval()
        with torch.no_grad():
            saidas_val = modelo(X_val_t)
            loss_val = criterio(saidas_val, y_val_t)

        historico_loss_treino.append(loss_treino.item())
        historico_loss_val.append(loss_val.item())

        if (epoca + 1) % 10 == 0:
            print(f"Época [{epoca+1}/{epocas}] - Loss Treino: {loss_treino.item():.4f} | Loss Validação: {loss_val.item():.4f}")

    return historico_loss_treino, historico_loss_val

def avaliar_e_salvar_graficos(modelo, dados, mapeamento_especies, historico_loss_treino, historico_loss_val):
    _, _, _, _, X_test_t, y_test_t = dados
    os.makedirs('figures', exist_ok=True)

    modelo.eval()
    with torch.no_grad():
        saidas_teste = modelo(X_test_t)
        _, predicoes = torch.max(saidas_teste, 1)

    y_test_np = y_test_t.numpy()
    predicoes_np = predicoes.numpy()

    nomes_especies = [mapeamento_especies[i] for i in range(3)]
    print("\n📊 --- RELATÓRIO DE AVALIAÇÃO NO TESTE ---")
    print(classification_report(y_test_np, predicoes_np, target_names=nomes_especies))

    # Gráfico de Perda
    plt.figure(figsize=(8, 5))
    plt.plot(historico_loss_treino, label='Perda Treino', color='blue')
    plt.plot(historico_loss_val, label='Perda Validação', color='orange')
    plt.xlabel('Época')
    plt.ylabel('Loss')
    plt.title('Evolução do Erro')
    plt.legend()
    plt.grid(True, linestyle='--')
    plt.tight_layout()
    plt.savefig('figures/curva_de_perda.png', dpi=300)
    plt.close()

    # Matriz de Confusão
    cm = confusion_matrix(y_test_np, predicoes_np)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Adelie', 'Chinstrap', 'Gentoo'],
                yticklabels=['Adelie', 'Chinstrap', 'Gentoo'])
    plt.xlabel('Previsto')
    plt.ylabel('Real')
    plt.title('Matriz de Confusão - Teste')
    plt.tight_layout()
    plt.savefig('figures/matriz_de_confusao.png', dpi=300)
    plt.close()

    print("✅ Gráficos atualizados salvos em 'figures/'!")