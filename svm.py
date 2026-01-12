from sklearn import svm
from sklearn import datasets
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import sklearn.kernel_approximation as ka
from sklearn.metrics import accuracy_score, make_scorer
from sklearn.model_selection import GridSearchCV
from matplotlib.colors import Normalize
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.datasets import make_circles, make_moons
import helper_functions

sns.set(
    context="notebook",
    style="whitegrid",
    rc={"figure.dpi": 120, "scatter.edgecolors": "k"},
)

def plot_data(X, y):
    """Plots the data and label assignment as a scatter plot."""
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Paired, edgecolors="k", zorder=10)
    plt.xticks([])
    plt.yticks([])
    plt.axis("tight")
    plt.show()

def fit_linear_svm(X, y):
    """Fits a svm with a linear kernel and no regularization to the data."""
    clf = svm.SVC(kernel="linear", C=1e10, max_iter=10000)
    clf.fit(X, y)
    return clf

def fit_rbf_svm(X, y):
    """Fits a svm with a rbf kernel and no regularization to the data."""
    clf = svm.SVC(kernel="rbf", C=1e10, gamma="auto")
    clf.fit(X, y)
    return clf

def plot_svm_C(X, y):
    """Plot the decision boundaries and support vectors for regularization constants:
    C=[2^-6, 2^-3, 1, 2^3, 2^6, 2^12]."""
    # min = -6, max = 12
    for C in range(-6, 13, 3):
        # Create an SVC object with the rbf kernel parameter
        clf = svm.SVC(kernel="rbf", C=2 ** C, max_iter=10000, gamma="auto")

        # Fit the hyperplane to the data
        clf.fit(X, y)

        # Plot data with hyperplane and support vectors
        plot_support_vectors(X, y, clf, title="$C=2^{%s}$" % C)

def run_grid_search(X_digits, y_digits, C_range, degree_range, gamma_range):
    """Defines and runs a grid search over the given hyperparameter ranges for
    rbf and polynomial kernel. Each run is evaluated by using a 5-fold-cross-validation."""
    # Define grid over parameters for rbf and poly kernel
    rbf_grid = {"kernel": ["rbf"], "C": C_range, "gamma": gamma_range}
    poly_grid = {"kernel": ["poly"], "C": C_range, "degree": degree_range}
    # GridSearch arguments
    args = dict(
        estimator=svm.SVC(), scoring=make_scorer(accuracy_score), cv=5, verbose=1, n_jobs=-1
    )
    # Run gridsearch on the RBF grid
    rbf_gs = GridSearchCV(param_grid=rbf_grid, **args).fit(X_digits, y_digits)
    poly_gs = GridSearchCV(param_grid=poly_grid, **args).fit(X_digits, y_digits)
    return poly_gs, rbf_gs

def grid_search_validation_accuracy():
    gamma_range = [2 ** i for i in range(-13, -4)]
    C_range = [2 ** i for i in range(-3, 4)]
    degree_range = range(1, 7)

    poly_gs, rbf_gs = run_grid_search(X_digits, y_digits, C_range, degree_range, gamma_range)

    plt.figure(figsize=(8, 4))
    plt.suptitle("GridSearch Validation Accuracy")
    visualize_gridsearch(
        poly_gs,
        C_range,
        degree_range,
        ylabel="C",
        xlabel="degree",
        title="SVM Poly Kernel",
        fignum=121,
        )
    visualize_gridsearch(
        rbf_gs,
        C_range,
        gamma_range,
        ylabel="C",
        xlabel="$\gamma$",
        title="SVM RBF Kernel",
        logx=True,
        fignum=122,
        cbar=True,
    )
    plt.show()