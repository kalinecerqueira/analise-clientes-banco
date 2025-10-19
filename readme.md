Classificação de Perfis de Clientes com IA

## Objetivo do Projeto

Este projeto demonstra um fluxo completo de Machine Learning para resolver um problema de negócio: a classificação de clientes de um banco para prever a adesão a um produto de depósito a prazo. O objetivo foi comparar dois algoritmos de classificação supervisionada, K-Nearest Neighbors (KNN) e Árvore de Decisão, para identificar o modelo com melhor desempenho na detecção de clientes potenciais.


## Tecnologias Utilizadas

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2C2D72?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge&logo=Matplotlib&logoColor=black)
![Seaborn](https://img.shields.io/badge/Seaborn-3776AB?style=for-the-badge&logo=Seaborn&logoColor=white)


## Estrutura do Projeto

O script `data.py` executa as seguintes etapas:
1.  Análise Exploratória (EDA): Carregamento dos dados, visualização da distribuição das variáveis e análise do desbalanceamento de classes.
2.  Pré-processamento: Codificação de variáveis categóricas (One-Hot Encoding) e padronização das variáveis numéricas (StandardScaler).
3.  Modelagem: Treinamento dos modelos KNN e Árvore de Decisão.
4.  Otimização: Busca pelo melhor valor de K para o KNN, utilizando o F1-Score como métrica.
5.  Avaliação: Análise dos modelos com base em Relatórios de Classificação e Matrizes de Confusão.
6.  Interpretação: Extração das variáveis mais importantes do modelo de Árvore de Decisão.


## Como Executar

1.  Clone o repositório:
    ```bash
    git clone [https://github.com/kalinecerqueira/analise-clientes-banco.git](https://github.com/kalinecerqueira/analise-clientes-banco.git)
    ```
2.  Navegue até a pasta do projeto:
    ```bash
    cd analise-clientes-banco
    ```
3.  Instale as dependências:
    ```bash
    pip install -r requirements.txt
    ```
4.  Execute o script principal:
    ```bash
    python data.py
    ```
    Os gráficos gerados serão salvos na pasta `images/`.


## Resultados e Conclusões

A Árvore de Decisão apresentou um desempenho superior ao KNN para o objetivo de negócio, alcançando um Recall de 51% na identificação de clientes que aceitaram a oferta, contra 42.6% do KNN. Isso significa uma maior capacidade de capturar oportunidades de negócio.

#### Matriz de Confusão (Árvore de Decisão)
<img src="imagens/05_matriz_arvore_decisao.png" alt="Matriz de Confusão da Árvore de Decisão" width="500"/>

#### Variáveis Mais Importantes
A análise de importância revelou que a duração da chamada (`duration`) é o fator mais preditivo. Para prospecção (antes da chamada), o modelo sugere focar em clientes com base no cenário macroeconômico (`nr.employed`, `euribor3m`) e em seu perfil demográfico (`age`).

<img src="imagens/06_importancia_variaveis.png" alt="Gráfico de Importância das Variáveis" width="700"/>