import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


# mean classifier score to density ratio
def score_to_ratio(scores):

    return scores / (1 - scores + 1e-9)


def bdt_scores(X_train, Y_train, X_val, Y_val, X_test, hyperparams_dict, X_template=None, X_grid=None, X_sts=None, return_history=False, seed=1, loss_plot_path="bdt_losses.png"):


    alt_test_data_splits = {}
    if X_template is not None:
        alt_test_data_splits["template"] = X_template
    if X_grid is not None:
        alt_test_data_splits["grid"] = X_grid
    if X_sts is not None:
        alt_test_data_splits["sts"] = X_sts   # standard test set, scored only (never trained on)


    # pool train + val; each ensemble member gets its own random stratified split of the pool
    X_pool = np.concatenate([X_train, X_val])
    Y_pool = np.concatenate([Y_train, Y_val])
    val_frac = len(X_val) / len(X_pool)

    print(f"X pool shape: {X_pool.shape}, val fraction: {val_frac:.2f}.")
    print(f"X test shape: {X_test.shape}.")

    """
    INITIALIZE SCORE OBJECTS
    """

    scores_test = np.zeros(len(X_test))
    alt_scores  = {alt_id: np.zeros(len(alt_test_data_splits[alt_id])) for alt_id in alt_test_data_splits}
    histories   = {0: {"train": [], "val": []}}

    """
    TRAIN ENSEMBLE OF TREES
    """

    for i_tree in range(hyperparams_dict["n_ensemble"]):

        if i_tree % 10 == 0:
            print("   Network number:", i_tree)

        # XGBoost settings passed through from the hyperparameters
        xgb_keys = ["n_estimators", "max_depth", "max_leaves", "grow_policy", "learning_rate",
                    "min_split_loss", "max_delta_step", "subsample", "early_stopping_rounds",
                    "sampling_method", "max_bin"]
        xgb_params = {k: hyperparams_dict[k] for k in xgb_keys if k in hyperparams_dict}
        bst_i = xgb.XGBClassifier(
                   **xgb_params,
                   tree_method="hist",
                   objective="binary:logistic",
                   random_state=seed * 1000 + i_tree,
                   n_jobs=1,
                   eval_metric="logloss")

        X_tr, X_va, Y_tr, Y_va = train_test_split(X_pool, Y_pool, test_size=val_frac, stratify=Y_pool.ravel(), random_state=seed * 1000 + i_tree)
        class_weight = {0: 1, 1: sum(Y_tr == 0)[0] / sum(Y_tr == 1)[0]}
        w_tr = (class_weight[0] * (1.0 - Y_tr) + class_weight[1] * Y_tr).ravel()
        w_va = (class_weight[0] * (1.0 - Y_va) + class_weight[1] * Y_va).ravel()

        bst_i.fit(X_tr, Y_tr, sample_weight=w_tr,
                          eval_set=[(X_tr, Y_tr), (X_va, Y_va)],
                          sample_weight_eval_set=[w_tr, w_va],
                          verbose=False)

        results_f = bst_i.evals_result()
        histories[0]["train"].append(results_f["validation_0"]["logloss"])
        histories[0]["val"].append(results_f["validation_1"]["logloss"])

        scores_test += bst_i.predict_proba(X_test, iteration_range=(0, bst_i.best_iteration))[:, 1]
        for alt_id in alt_test_data_splits:
            alt_scores[alt_id] += bst_i.predict_proba(alt_test_data_splits[alt_id], iteration_range=(0, bst_i.best_iteration))[:, 1]

    scores_test /= hyperparams_dict["n_ensemble"]
    for alt_id in alt_scores:
        alt_scores[alt_id] /= hyperparams_dict["n_ensemble"]



    out = {"scores": scores_test}
    if X_template is not None:
        out["template_scores"] = alt_scores["template"]
    if X_grid is not None:
        out["grid_scores"] = alt_scores["grid"]
    if X_sts is not None:
        out["sts_scores"] = alt_scores["sts"]
    if return_history:
        out["histories"] = histories

    # loss curve figure, skipped when no path is given
    if loss_plot_path is not None:
        plot_bdt_losses(histories, save_path=loss_plot_path)

    return out

def plot_bdt_losses(histories, save_path="bdt_losses.png"):
    num_folds = len(histories)
    fig, axes = plt.subplots(1, num_folds, figsize=(5 * num_folds, 4), sharey=True)
    if num_folds == 1:
        axes = [axes]

    for i_fold, ax in enumerate(axes):
        fold_h = histories[i_fold]
        for train_loss, val_loss in zip(fold_h["train"], fold_h["val"]):
            ax.plot(train_loss, color="steelblue",  alpha=0.4, linewidth=0.8)
            ax.plot(val_loss,   color="darkorange", alpha=0.4, linewidth=0.8)

        ax.plot([], [], color="steelblue",  label="train")
        ax.plot([], [], color="darkorange", label="val")
        ax.set_title(f"Fold {i_fold}")
        ax.set_xlabel("Boosting round")
        if i_fold == 0:
            ax.set_ylabel("Log loss")
        ax.legend(fontsize=8)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return fig
