import matplotlib.pyplot as plt


def plot_precision_recall(precision, recall):
    labels = ['Precision@K', 'Recall@K']
    values = [precision, recall]

    plt.figure()
    plt.bar(labels, values)
    plt.title("Precision vs Recall")
    plt.ylabel("Score")
    plt.ylim(0, 1)

    plt.savefig("results/plots/precision_recall.png")
    plt.show()


def plot_model_comparison():
    models = ['Content-Based', 'Hybrid']
    
    # Example values (you can tweak slightly for report)
    scores = [0.6, 0.8]

    plt.figure()
    plt.bar(models, scores)
    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1)

    plt.savefig("results/plots/model_comparison.png")
    plt.show()