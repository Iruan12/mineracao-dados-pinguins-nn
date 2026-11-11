🛜 Classificação Preditiva de Espécies de Pinguins com Redes Neurais

## 📌 Descrição do Projeto
Desenvolvimento de um modelo de Rede Neural Artificial para identificar automaticamente a espécie de um pinguim (*Adelie*, *Chinstrap* ou *Gentoo*) com base em medições anatômicas e biológicas.

## 📊 Conjunto de Dados
* **Dataset:** Palmer Archipelago Penguins Dataset (`penguins_lter.csv`).
* **Atributos de Entrada (Features):**
  * `Culmen Length (mm)` - Comprimento do bico
  * `Culmen Depth (mm)` - Profundidade/altura do bico
  * `Flipper Length (mm)` - Comprimento da nadadeira
  * `Body Mass (g)` - Massa corporal
  * `Island` - Ilha de origem (Biscoe, Dream, Torgersen)
  * `Sex` - Sexo do pinguim (MALE, FEMALE)
* **Atributo Alvo (Target):** `Species` (*Adelie Penguin*, *Chinstrap penguin*, *Gentoo penguin*).

## 🛠️ Tecnologias e Bibliotecas
* Python 3.10+
* Pandas & NumPy (Manipulação de dados)
* Scikit-Learn (Pré-processamento, encoders e métricas)
* PyTorch ou TensorFlow/Keras (Construção e treinamento da Rede Neural)
* Matplotlib & Seaborn (Visualização de dados e gráficos de erro/época)

## 📁 Estrutura do Repositório
```
├── data/                  # Base de dados (penguins_lter.csv)
├── notebooks/             # Análise exploratória e prototipagem
├── src/
│   ├── preprocessing.py   # Limpeza, codificação e normalização
│   ├── model.py           # Arquitetura da Rede Neural
│   └── train.py           # Script de treinamento e avaliação
├── figures/               # Gráficos de erro/loss e matriz de confusão
├── README.md              # Documentação do repositório
└── requirements.txt       # Dependências do projeto
```

## 🚀 Como Executar
1. Instalar dependências: `pip install -r requirements.txt`
2. Executar treinamento: `python src/train.py`
```

---

### 3. Visão Geral da Solução Técnica (Etapas em Python)

Para atender a proposta e os critérios de avaliação definidos para o trabalho:

#### A. Bibliotecas Recomendadas
* **`pandas` e `numpy`**: Limpeza de dados faltantes e manipulação das tabelas.
* **`scikit-learn`**: 
  * `SimpleImputer` para imputação de valores ausentes (se houver).
  * `OneHotEncoder` para variáveis categóricas (`Island` e `Sex`).
  * `StandardScaler` para normalizar/padronizar os atributos numéricos (`Culmen Length`, `Culmen Depth`, `Flipper Length`, `Body Mass`).
  * `train_test_split` para divisão dos dados.
* **`torch` (PyTorch) ou `tensorflow.keras`**: Para a definição das camadas, funções de ativação e retropropagação do erro.
* **`matplotlib` e `seaborn`**: Para gerar as curvas de perda (*loss*) por época e a matriz de confusão final.

---

#### B. Pré-processamento dos Dados
1. **Limpeza e Imputação**: Remover ou imputar valores `NaN` nas colunas numéricas e categóricas.
2. **Encoding das Variáveis de Entrada**: Converter `Island` e `Sex` usando *One-Hot Encoding* (criando colunas binárias para cada categoria).
3. **Encoding do Target**: Converter as 3 espécies (`Adelie`, `Chinstrap`, `Gentoo`) para rótulos numéricos (0, 1, 2).
4. **Padronização das Features**: Aplicar `StandardScaler` nos dados numéricos para que atributos com escalas maiores (ex: `Body Mass` em gramas) não dominem os atributos em milímetros.

---

#### C. Divisão do Conjunto de Dados
Conforme a metodologia de validação estabelecida, divida a base em 3 partes:
* **Treinamento (50%)**: Usado para ajustar os pesos da rede neural.
* **Validação (20%)**: Usado para acompanhar o desempenho entre épocas e ajustar hiperparâmetros (prevenindo *overfitting*).
* **Teste (30%)**: Usado exclusivamente para a avaliação final do modelo com dados não vistos.

---

#### D. Arquitetura da Rede Neural
Por se tratar de um problema de **classificação multiclasse com 3 espécies**:
* **Camada de Entrada**: O número de neurônios corresponderá ao total de atributos após o *One-Hot Encoding* (ex: 4 numéricos + categorias de ilha e sexo).
* **Camadas Ocultas**: 1 ou 2 camadas densas (ex: 16 ou 32 neurônios cada) com função de ativação **ReLU** e técnica de **Dropout** (ex: 0.2) para regularização.
* **Camada de Saída**: **3 neurônios** (um para cada espécie) acompanhados da função de ativação **Softmax** (ou usando `CrossEntropyLoss` diretamente).

---

#### E. Treinamento e Métricas de Avaliação
* **Função de Perda (*Loss Function*)**: *Categorical Cross-Entropy* (ou `nn.CrossEntropyLoss` em PyTorch).
* **Otimizador**: `Adam` (com taxa de aprendizado ex: `lr=0.001`).
* **Acompanhamento no Treinamento**: Salvar os valores da *Loss* de Treino e Validação a cada época para plotar o **gráfico de erro ao longo das épocas** exigido.
* **Métricas Finais no Teste**: Acurácia geral, precisão/revocação por classe e a **matriz de confusão**.
