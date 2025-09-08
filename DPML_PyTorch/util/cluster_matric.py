import numpy as np
from sklearn.metrics import normalized_mutual_info_score, f1_score
# from sklearn.metrics.cluster.supervised import check_clusterings
from sklearn.cluster import KMeans
from scipy import sparse as sp
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import scipy.io as io

def cluster(data, missingrate,method, n_clusters, features, labels, count=10, rt=False ):
    """
    :param missingrate: missing rate
    :param n_clusters: number of categories
    :param features: input to be clustered
    :param labels: ground truth of input
    :param count:  times of clustering
    :return: average acc and its standard deviation,
             average nmi and its standard deviation
    """
    pred_all = []
    for i in range(count):
        km = KMeans(n_clusters=n_clusters, random_state=i)
        pred = km.fit_predict(features)
        pred_all.append(pred)
    gt = np.reshape(labels, np.shape(pred))
    if np.min(gt) == 1:
        gt -= 1
    acc_array, nmi_array, RI_array, f1_array,acc_avg, acc_std, nmi_avg, nmi_std, RI_avg, RI_std, f1_avg, f1_std  = get_avg_matric(gt, pred_all, count)

    print(f'Clustering results for {method} (missing rate: {missingrate}):\n' 
          f'ACC = {acc_avg:.2f} ± {acc_std:.2f}\n' 
          f'NMI = {nmi_avg:.2f} ± {nmi_std:.2f}\n' 
          f'RI  = {RI_avg:.2f} ± {RI_std:.2f}\n' 
          f'F1  = {f1_avg:.2f} ± {f1_std:.2f}')

    if rt:
        return acc_array, nmi_array, RI_array, f1_array,acc_avg, acc_std, nmi_avg, nmi_std, RI_avg, RI_std, f1_avg, f1_std


def get_avg_matric(y_true, y_pred, count, rt=False):
    acc_array = np.zeros(count)
    nmi_array = np.zeros(count)
    RI_array = np.zeros(count)
    f1_array = np.zeros(count)
    for i in range(count):
        acc_array[i] = cluster_acc(y_true, y_pred[i])
        nmi_array[i] = normalized_mutual_info_score(y_true, y_pred[i])*100
        RI_array[i] = rand_index_score(y_true, y_pred[i])*100
        f1_array[i] = b3_precision_recall_fscore(y_true, y_pred[i])*100
    acc_avg, acc_std = acc_array.mean(), acc_array.std()
    nmi_avg, nmi_std = nmi_array.mean(), nmi_array.std()
    RI_avg, RI_std = RI_array.mean(), RI_array.std()
    f1_avg, f1_std = f1_array.mean(), f1_array.std()

    return acc_array,nmi_array,RI_array,f1_array,acc_avg, acc_std, nmi_avg, nmi_std, RI_avg, RI_std, f1_avg, f1_std


def cluster_acc(Y, Y_pred):
    from scipy.optimize import linear_sum_assignment
    assert Y_pred.size == Y.size
    D = max(Y_pred.max(), Y.max())+1
    w = np.zeros((D,D), dtype=np.int64)
    for i in range(Y_pred.size):
        w[Y_pred[i], Y[i]] += 1
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    return w[row_ind, col_ind].sum()*1.0/Y_pred.size*100


def rand_index_score(labels_true, labels_pred):
    # labels_true, labels_pred = check_clusterings(labels_true, labels_pred)
    n_samples = labels_true.shape[0]
    # Special limit cases
    if (np.unique(labels_true).shape[0] == np.unique(labels_pred).shape[0] == 1 or
            np.unique(labels_true).shape[0] == np.unique(labels_pred).shape[0] == 0 or
            np.unique(labels_true).shape[0] == np.unique(labels_pred).shape[0] == n_samples):
        return 1.0

    contingency = contingency_matrix(labels_true, labels_pred)
    
    from scipy.special import comb
    
    tp_plus_fp = comb(np.sum(contingency, axis=0), 2).sum()
    tp_plus_fn = comb(np.sum(contingency, axis=1), 2).sum()
    tp = comb(contingency, 2).sum()
    fp = tp_plus_fp - tp
    fn = tp_plus_fn - tp
    tn = comb(n_samples, 2) - tp - fp - fn
    
    return (tp + tn) / (tp + fp + fn + tn)

def contingency_matrix(labels_true, labels_pred, eps=None, sparse=False):
    if eps is not None and sparse:
        raise ValueError("Cannot set 'eps' when sparse=True")

    classes, class_idx = np.unique(labels_true, return_inverse=True)
    clusters, cluster_idx = np.unique(labels_pred, return_inverse=True)
    n_classes = classes.shape[0]
    n_clusters = clusters.shape[0]
    contingency = sp.coo_matrix((np.ones(class_idx.shape[0]),
                                 (class_idx, cluster_idx)),
                                shape=(n_classes, n_clusters),
                                dtype=np.int64)
    if sparse:
        contingency = contingency.tocsr()
        contingency.sum_duplicates()
    else:
        contingency = contingency.toarray()
        if eps is not None:
            contingency = contingency + eps
    return contingency


def b3_precision_recall_fscore(labels_true, labels_pred):
    # labels_true, labels_pred = check_clusterings(labels_true, labels_pred)

    if labels_true.shape == (0,):
        raise ValueError("input labels must not be empty.")

    n_samples = len(labels_true)
    true_clusters = {}
    pred_clusters = {}

    for i in range(n_samples):
        true_cluster_id = labels_true[i]
        pred_cluster_id = labels_pred[i]

        if true_cluster_id not in true_clusters:
            true_clusters[true_cluster_id] = set()
        if pred_cluster_id not in pred_clusters:
            pred_clusters[pred_cluster_id] = set()

        true_clusters[true_cluster_id].add(i)
        pred_clusters[pred_cluster_id].add(i)

    precision = 0.0
    recall = 0.0

    for i in range(n_samples):
        true_cluster_i = true_clusters[labels_true[i]]
        pred_cluster_i = pred_clusters[labels_pred[i]]
        
        intersection = true_cluster_i.intersection(pred_cluster_i)
        
        precision += len(intersection) / len(pred_cluster_i)
        recall += len(intersection) / len(true_cluster_i)

    precision /= n_samples
    recall /= n_samples

    f_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return f_score


def tsne(H, Y):
    tsne = TSNE(random_state=0)
    view = tsne.fit_transform(H)
    n_class = len(np.unique(Y))
    plt.figure(figsize=(10, 10), dpi=80)
    plt.scatter(view[:, 0], view[:, 1], c=Y.squeeze(), s=16, cmap=plt.cm.get_cmap('jet', n_class))
    plt.colorbar(ticks=range(n_class + 1))
    plt.show()