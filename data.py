import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# PASSO 1: EXPLORAÇÃO DOS DADOS (EDA)
# ==============================================================================
print("Iniciando o script...")
nome_arquivo = 'bank-additional-full.csv'
try:
    df = pd.read_csv(nome_arquivo, sep=';')
    print("Dataset carregado com sucesso do arquivo local!")
except FileNotFoundError:
    df = None
    print(f"❌ Erro: O arquivo '{nome_arquivo}' não foi encontrado.")
except Exception as e:
    df = None
    print(f"❌ Ocorreu um erro ao carregar o dataset: {e}")

if df is not None:
    sns.set_style('whitegrid')
    plt.figure(figsize=(6, 4))
    sns.countplot(x='y', data=df)
    plt.title('Distribuição da Variável Alvo (y)')
    plt.savefig('01_distribuicao_alvo.png') 
    plt.close() 

    plt.figure(figsize=(10, 6))
    sns.histplot(df['age'], bins=30, kde=True)
    plt.title('Distribuição de Idade dos Clientes')
    plt.xlabel('Idade')
    plt.ylabel('Contagem')
    plt.savefig('02_distribuicao_idade.png') 
    plt.close() 
    print("Gráficos da análise inicial salvos como arquivos PNG.")

# ==============================================================================
# PASSO 2: PRÉ-PROCESSAMENTO DOS DADOS
# ==============================================================================
if df is not None:
    print("\nIniciando o Passo 2: Pré-processamento dos Dados...")
    X = df.drop('y', axis=1)
    y = df['y'].map({'no': 0, 'yes': 1})
    X = pd.get_dummies(X, drop_first=True)

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    from sklearn.preprocessing import StandardScaler
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.drop('y', errors='ignore')
    scaler = StandardScaler()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
    print("Pré-processamento concluído.")

# ==============================================================================
# PASSOS 3, 4 e 5: MODELAGEM E AVALIAÇÃO
# ==============================================================================
if 'X_train' in locals():
    print("\nIniciando os Passos 3, 4 e 5: Modelagem e Avaliação...")
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay, f1_score

    # --- Modelo KNN (K=5) ---
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    y_pred_knn = knn.predict(X_test)

    cm_knn = confusion_matrix(y_test, y_pred_knn)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_knn, display_labels=['Não Aceitou', 'Aceitou'])
    disp.plot()
    plt.title('Matriz de Confusão para o Modelo KNN (K=5)')
    plt.savefig('03_matriz_knn_k5.png') 
    plt.close() 

    # --- Otimização do KNN ---
    print("Buscando o melhor valor de K para o KNN... (Isso pode levar um minuto)")
    k_values = range(1, 26, 2)
    f1_scores = []
    for k in k_values:
        knn_opt = KNeighborsClassifier(n_neighbors=k)
        knn_opt.fit(X_train, y_train)
        score = f1_score(y_test, knn_opt.predict(X_test), pos_label=1)
        f1_scores.append(score)

    plt.figure(figsize=(10, 6))
    plt.plot(k_values, f1_scores, marker='o', linestyle='--')
    plt.title('F1-Score vs. Valor de K para KNN')
    plt.xlabel('Valor de K')
    plt.ylabel('F1-Score (para a classe "Aceitou")')
    plt.xticks(k_values)
    plt.grid(True)
    plt.savefig('04_otimizacao_knn.png') 
    plt.close() 

    # --- Modelo Árvore de Decisão ---
    dtree = DecisionTreeClassifier(random_state=42)
    dtree.fit(X_train, y_train)
    y_pred_dt = dtree.predict(X_test)

    cm_dt = confusion_matrix(y_test, y_pred_dt)
    disp_dt = ConfusionMatrixDisplay(confusion_matrix=cm_dt, display_labels=['Não Aceitou', 'Aceitou'])
    disp_dt.plot()
    plt.title('Matriz de Confusão para a Árvore de Decisão')
    plt.savefig('05_matriz_arvore_decisao.png') 
    plt.close() 

    # --- Importância das Variáveis ---
    importances = pd.DataFrame({'Variável': X.columns, 'Importância': dtree.feature_importances_})
    importances = importances.sort_values(by='Importância', ascending=False)
    plt.figure(figsize=(10, 8))
    sns.barplot(x='Importância', y='Variável', data=importances.head(10), palette='viridis')
    plt.title('Top 10 Variáveis Mais Importantes (Árvore de Decisão)')
    plt.tight_layout() 
    plt.savefig('06_importancia_variaveis.png') 
    plt.close() 
    print("Todos os gráficos dos modelos foram salvos como arquivos PNG.")

print("\n--- Relatórios Finais de Classificação ---")
if 'y_pred_knn' in locals():
    print("\n--- Relatório de Classificação (KNN com K=5) ---")
    print(classification_report(y_test, y_pred_knn, target_names=['Não Aceitou (0)', 'Aceitou (1)']))
if 'y_pred_dt' in locals():
    print("\n--- Relatório de Classificação (Árvore de Decisão) ---")
    print(classification_report(y_test, y_pred_dt, target_names=['Não Aceitou (0)', 'Aceitou (1)']))
if 'importances' in locals():
    print("\n--- Top 10 Variáveis Mais Importantes ---")
    print(importances.head(10))

print("\nFim do script.")