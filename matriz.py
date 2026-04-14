#Matriz de Confusão e Fronteiras de Decisão - Dataset: Iris
# ================================

# 1) Importar bibliotecas
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

# 2) Carregar dataset
iris = load_iris()
X = iris.data     # características
y = iris.target   # classes

# 3) Separar treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# 4) Criar e treinar o modelo kNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# 5) Fazer previsões
y_pred = knn.predict(X_test)

# 6) Avaliar modelo com matriz de confusão
cm = confusion_matrix(y_test, y_pred)
acc = accuracy_score(y_test, y_pred)

# 7) Visualizar matriz de confusão
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d",
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.xlabel("Previsto")
plt.ylabel("Real")
plt.title(f"Matriz de Confusão (Acurácia = {acc:.2f})")
plt.show()

# Função para plotar fronteira de decisão
def plot_decision_boundary(X, y, model, title):
    X = X[:, :2]  # pegar só as 2 primeiras features
    h = .02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8,6))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF']))
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor='k',
                cmap=ListedColormap(['#FF0000', '#00FF00', '#0000FF']))
    plt.xlabel(iris.feature_names[0])
    plt.ylabel(iris.feature_names[1])
    plt.title(title)
    plt.show()

# Treinando novamente só com 2 features para visualização
X_vis = X[:, :2]
X_train_vis, X_test_vis, y_train_vis, y_test_vis = train_test_split(
    X_vis, y, test_size=0.3, random_state=42, stratify=y
)

# Escalar dados
scaler_vis = StandardScaler()
X_train_vis_scaled = scaler_vis.fit_transform(X_train_vis)
X_test_vis_scaled = scaler_vis.transform(X_test_vis)

# Treinar modelos
tree_vis = DecisionTreeClassifier(max_depth=3, random_state=42)
tree_vis.fit(X_train_vis_scaled, y_train_vis)

knn_vis = KNeighborsClassifier(n_neighbors=5)
knn_vis.fit(X_train_vis_scaled, y_train_vis)

# Plotar fronteiras de decisão
plot_decision_boundary(X_train_vis_scaled, y_train_vis, tree_vis, "Fronteira de Decisão - Árvore")
plot_decision_boundary(X_train_vis_scaled, y_train_vis, knn_vis, "Fronteira de Decisão - KNN")