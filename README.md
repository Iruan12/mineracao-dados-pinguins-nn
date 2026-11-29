# Classificação de espécies de pinguins com rede neural

Projeto de classificação multiclasse usando a base Palmer Penguins e PyTorch. O modelo prevê uma de três espécies a partir de medidas corporais e informações categóricas.

Atualmente o programa avalia o conjunto de teste e gera gráficos; ainda não salva o modelo nem oferece uma rotina de inferência para novos registros.

## Dados e fluxo

O arquivo utilizado é `data/penguins_lter.csv`. São selecionadas estas entradas:

- Comprimento e profundidade do bico, comprimento da nadadeira e massa corporal;
- Ilha e sexo do pinguim.

O programa remove registros incompletos, codifica espécie como alvo numérico e aplica one-hot encoding a ilha e sexo. Os dados são divididos de forma estratificada em aproximadamente 50% treino, 20% validação e 30% teste. O `StandardScaler` é ajustado somente com o conjunto de treino.

A rede em `src/model.py` tem uma camada oculta de 16 neurônios com ReLU e uma saída de 3 classes. O treinamento usa Adam e `CrossEntropyLoss`; a saída da rede são logits, portanto não se aplica Softmax antes dessa função de perda.

## Instalação e execução

Para evitar instalar as dependências CUDA do PyTorch, crie um ambiente limpo e instale a versão somente CPU:

```bash
python3 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python src/main.py
```

No Windows, crie o ambiente com `py -m venv .venv-cpu` e ative-o com `.venv-cpu\Scripts\Activate.ps1`. Para outras plataformas ou versões de Python, consulte o [seletor oficial de instalação do PyTorch](https://pytorch.org/get-started/locally/).

O comando deve ser executado a partir da raiz do repositório, pois os caminhos do CSV e dos gráficos são relativos à pasta atual. O treinamento usa sementes fixas para a divisão dos dados e inicialização da rede.

## Resultados

O programa imprime o relatório de classificação sobre o conjunto de teste e salva:

- `figures/curva_de_perda.png`: perdas de treino e validação por época;
- `figures/matriz_de_confusao.png`: previsões versus rótulos reais do teste.

Jupyter não é necessário para executar o fluxo atual. Se quiser usá-lo para exploração em notebooks, instale-o separadamente com `python -m pip install jupyter`.
