import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)


def compute_all_metrics(y_true, y_pred, target_names=("Non-rumour", "Rumour")):
    """
    Computes standard evaluation metrics for binary or multi-class rumour/veracity detection.
    Target convention (default binary): 0 = Non-rumour, 1 = Rumour.
    Explicitly passes labels=range(len(target_names)) so missing classes in small splits never crash.
    """
    labels = list(range(len(target_names)))
    acc = accuracy_score(y_true, y_pred)
    macro_p = precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    macro_r = recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)

    # Class-specific scores aligned strictly with target_names
    f1_per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    prec_per_class = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    rec_per_class = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    return {
        "accuracy": float(acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "class_metrics": {
            target_names[i]: {
                "precision": float(prec_per_class[i]),
                "recall": float(rec_per_class[i]),
                "f1": float(f1_per_class[i]),
            }
            for i in range(len(target_names))
        },
        "confusion_matrix": cm,
    }


def compute_binary_prob_metrics(y_true, y_prob_pos, threshold: float = 0.5, target_names=("Non-misinformation", "Misinformation (False)")):
    """Đánh giá bài toán nhị phân mất cân bằng (Misinformation vs Rest) kèm AUROC, AUPRC và F1 tại ngưỡng threshold."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob_pos = np.asarray(y_prob_pos, dtype=np.float64)
    y_pred = (y_prob_pos >= threshold).astype(np.int64)

    metrics = compute_all_metrics(y_true, y_pred, target_names=target_names)
    metrics["threshold"] = float(threshold)
    metrics["positive_count"] = int(y_true.sum())
    metrics["predicted_positive_count"] = int(y_pred.sum())

    if len(np.unique(y_true)) == 2:
        metrics["auroc"] = float(roc_auc_score(y_true, y_prob_pos))
        metrics["auprc"] = float(average_precision_score(y_true, y_prob_pos))
    else:
        metrics["auroc"] = None
        metrics["auprc"] = None
    return metrics


def find_best_f1_threshold(y_true, y_prob_pos, min_thresh: float = 0.05, max_thresh: float = 0.90, num_steps: int = 86) -> float:
    """Tìm ngưỡng tối ưu F1 của lớp positive (Misinformation) trên tập validation (tránh rò rỉ test)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob_pos = np.asarray(y_prob_pos, dtype=np.float64)
    if y_true.sum() == 0:
        return 0.5

    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(min_thresh, max_thresh, num_steps):
        preds = (y_prob_pos >= t).astype(np.int64)
        score = f1_score(y_true, preds, pos_label=1, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t


def print_metrics_summary(metrics, prefix=""):
    print(f"{prefix}Accuracy: {metrics['accuracy']:.4f}")
    print(f"{prefix}Macro-F1: {metrics['macro_f1']:.4f} (P: {metrics['macro_precision']:.4f}, R: {metrics['macro_recall']:.4f})")
    if metrics.get("auroc") is not None:
        print(f"{prefix}AUROC: {metrics['auroc']:.4f} | AUPRC: {metrics['auprc']:.4f} | Thresh: {metrics.get('threshold', 0.5):.3f}")
    for cls_name, vals in metrics["class_metrics"].items():
        print(f"{prefix}  - {cls_name}: F1={vals['f1']:.4f}, P={vals['precision']:.4f}, R={vals['recall']:.4f}")
