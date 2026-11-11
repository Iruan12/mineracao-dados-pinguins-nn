import pandas as pd
import numpy as np

#===========================================
# Passo 1: Carregando e inspecionando dados
#===========================================
# 1. Carregando o arquivo de dados

df = pd.read_csv("./data/penguins_lter.csv")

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

# 3. Confirmar o resultado da limpeza
print(f"Linhas originais: {len(df)}") 
print(f"Linhas após limpeza: {len(df_limpo)}") 
print("\\n--- Primeiras linhas do dataset limpo ---") 
print(df_limpo.head())

#===========================================
# Passo 3: Codificação (Texto para números)
#===========================================

#1. Mapear 'Species' (alvo) para 0, 1 e 2
df_limpo['Species'] = df_limpo['Species'].astype('category')
mapeamento_especies = dict(enumerate(df_limpo['Species'].cat.categories))
df_limpo['Target'] = df_limpo['Species'].cat.codes

# 2. One-Hot Encoding para entradas categóricas ('Island' e 'Sex')
df_processado = pd.get_dummies(df_limpo.drop(columns=['Species']), columns=['Island', 'Sex'], dtype=int) 

print("\\n✅ Mapeamento das Espécies:") 
for codigo, nome in mapeamento_especies.items(): 
        print(f" Classe {codigo}: {nome}")
