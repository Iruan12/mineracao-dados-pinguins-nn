import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch 

def carregar_e_preparar_dados(caminho_csv="./data/penguins_lter.csv"):

    #===========================================
    # Passo 1: Carregando e inspecionando dados
    #===========================================
    # 1. Carregando o arquivo de dados

    df = pd.read_csv(caminho_csv)

    #===========================================
    # Passo 2: Filtragem e Limpeza
    #===========================================

    coluna_relevantes = [
        'Culmen Length (mm)',
        'Culmen Depth (mm)',
        'Flipper Length (mm)',
        'Body Mass (g)',
        'Island',
        'Sex',
        'Species'
    ]

    df_filtrado = df[coluna_relevantes].copy()

    # 1. Remover linhas com qualquer valor ausente (NaN)
    df_limpo = df_filtrado.dropna().copy()

    # 2. Limpeza adicional
    df_limpo = df_limpo[df_limpo['Sex'] != '.'].copy()

    #===========================================
    # Passo 3: Codificação (Texto para números)
    #===========================================

    #1. Mapear 'Species' (alvo) para 0, 1 e 2
    df_limpo['Species'] = df_limpo['Species'].astype('category')
    mapeamento_especies = dict(enumerate(df_limpo['Species'].cat.categories))
    df_limpo['Target'] = df_limpo['Species'].cat.codes

    # 2. One-Hot Encoding para entradas categóricas ('Island' e 'Sex')
    df_processado = pd.get_dummies(df_limpo.drop(columns=['Species']), columns=['Island', 'Sex'], dtype=int) 

    #===========================================
    # Passo 4: Divisão e Padronização dos Dados
    #===========================================

    # 1. Separar Entradas (x) e Alvo (y)
    X = df_processado.drop(columns=['Target'])
    y = df_processado['Target']

    # 2. Primeira divisão: Separar 30% para Teste (ficam 70% temporários em X_temp)
                                                
    X_temp, X_test, y_temp, y_test = train_test_split( X, y, test_size=0.30, random_state=42, stratify=y )

    # 3. Segunda divisão: Dos 70% temporários, separar 50% Treino e 20% Validação (2/7 ≈ 28.57%)

    X_train, X_val, y_train, y_val = train_test_split( X_temp, y_temp, test_size=(2/7), random_state=42, stratify=y_temp )

    # 5. Padronização das variáveis numéricas (StandardScaler)

    scaler = StandardScaler()

    colunas_numericas = ['Culmen Length (mm)', 'Culmen Depth (mm)', 'Flipper Length (mm)', 'Body Mass (g)']

    X_train[colunas_numericas] = scaler.fit_transform(X_train[colunas_numericas])

    X_val[colunas_numericas] = scaler.transform(X_val[colunas_numericas])
    X_test[colunas_numericas] = scaler.transform(X_test[colunas_numericas])


    # 6. Converter para Tensores do PyTorch
    X_train_t = torch.tensor(X_train.values, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.values, dtype=torch.long)
    X_val_t = torch.tensor(X_val.values, dtype=torch.float32)
    y_val_t = torch.tensor(y_val.values, dtype=torch.long)
    X_test_t = torch.tensor(X_test.values, dtype=torch.float32)
    y_test_t = torch.tensor(y_test.values, dtype=torch.long)

    return (X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t), mapeamento_especies, X_train.shape[1]