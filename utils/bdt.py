import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.utils import shuffle




# mean classifier score to density ratio
def score_to_ratio(scores):

    return scores / (1 - scores + 1e-9)


# ensemble of BDT classifiers: fit on train/val, return raw ensemble-mean scores on the test set plus optional template/grid sets and histories
def bdt_scores_kfold(data_samples, bkg_samples, middle_bin_indices, num_folds, hyperparams_dict, X_template=None, X_grid=None, return_history=False, seed=1):

    # Define SR and SB from data_samples using mass column (col 0) and middle_bin_indices as SR bin edges
    sr_mask      = (data_samples[:, 0] >= middle_bin_indices[0]) & (data_samples[:, 0] <= middle_bin_indices[-1])
    SR_features  = data_samples[sr_mask,  1:]   # SR features, label 1 for training
    SB_features  = data_samples[~sr_mask, 1:]   # SB features, scored only (not trained on)
    SR_orig_idx  = np.where(sr_mask)[0]          # positions in data_samples
    SB_orig_idx  = np.where(~sr_mask)[0]
    bkg_features = bkg_samples[:, 1:]            # background features, label 0 for training

    test_data_splits = {i: 0 for i in range(num_folds)}

    # split the alternative test sets (template/grid scored in every fold and averaged)
    alt_test_data_splits = {}
    if X_template is not None:
        alt_test_data_splits["template"] = X_template
    if X_grid is not None:
        alt_test_data_splits["grid"] = X_grid

    # shuffle SR and SB (tracking positions) and bkg before splitting into folds
    SR_features, SR_orig_idx = shuffle(SR_features, SR_orig_idx, random_state=seed)
    SB_features, SB_orig_idx = shuffle(SB_features, SB_orig_idx, random_state=seed)
    bkg_features             = shuffle(bkg_features,              random_state=seed)

    SR_splits     = np.array_split(SR_features,  num_folds)
    SR_idx_splits = np.array_split(SR_orig_idx,  num_folds)
    SB_splits     = np.array_split(SB_features,  num_folds)
    SB_idx_splits = np.array_split(SB_orig_idx,  num_folds)
    bkg_splits    = np.array_split(bkg_features, num_folds)

    all_scores = np.zeros(len(data_samples))
    if X_template is not None:
        template_scores_acc = np.zeros(len(X_template))
    if X_grid is not None:
        grid_scores_acc = np.zeros(len(X_grid))
    fold_histories = {i: {"train": [], "val": []} for i in range(num_folds)}

    for i_fold in range(num_folds):

        """
        ASSEMBLE THE TRAIN / VAL / TEST DATA
        """

        training_data, training_labels   = [], []
        validation_data, validation_labels = [], []
        test_data     = []
        test_orig_idx = []

        n_SR_test = 0
        n_SB_test = 0
        for ii in range(num_folds):

            # test: held-out SR fold + SB fold only (bkg not scored)
            if ii == i_fold:
                n_SR_test = SR_splits[ii].shape[0]
                n_SB_test = SB_splits[ii].shape[0]
                test_data.append(SR_splits[ii])
                test_orig_idx.append(SR_idx_splits[ii])
                test_data.append(SB_splits[ii])
                test_orig_idx.append(SB_idx_splits[ii])

            # validation: SR (label 1) + bkg (label 0)
            elif ((ii+1) % num_folds) == i_fold:
                validation_data.append(SR_splits[ii])
                validation_labels.append(np.ones((SR_splits[ii].shape[0], 1)))
                validation_data.append(bkg_splits[ii])
                validation_labels.append(np.zeros((bkg_splits[ii].shape[0], 1)))

            # training: SR (label 1) + bkg (label 0)
            else:
                training_data.append(SR_splits[ii])
                training_labels.append(np.ones((SR_splits[ii].shape[0], 1)))
                training_data.append(bkg_splits[ii])
                training_labels.append(np.zeros((bkg_splits[ii].shape[0], 1)))

        X_train_fold     = np.concatenate(training_data)
        Y_train_fold     = np.concatenate(training_labels)
        X_val_fold       = np.concatenate(validation_data)
        Y_val_fold       = np.concatenate(validation_labels)
        X_test_fold      = np.concatenate(test_data)       # SR + SB + bkg for this fold
        fold_orig_idx    = np.concatenate(test_orig_idx)   # SR then SB → data_samples positions

        test_data_splits[i_fold] = X_test_fold

        """
        SORT THE WEIGHTS OUT
        """

        # First do the weights for the regular BC (non-decorr)
        class_weight = {0: 1, 1: sum(Y_train_fold==0)[0]/sum(Y_train_fold==1)[0]}
        class_weights_train = class_weight[0]*(1.0-Y_train_fold)+class_weight[1]*Y_train_fold
        class_weights_val   = class_weight[0]*(1.0-Y_val_fold)  +class_weight[1]*Y_val_fold

        w_train_fold = class_weights_train.ravel()
        w_val_fold   = class_weights_val.ravel()

        print(f"X train shape: {X_train_fold.shape}, Y train shape: {Y_train_fold.shape}, w train shape: {w_train_fold.shape}.")
        print(f"X val shape: {X_val_fold.shape}, Y val shape: {Y_val_fold.shape}, w val shape: {w_val_fold.shape}.")
        print(f"X test shape: {X_test_fold.shape} (SR: {n_SR_test}, SB: {n_SB_test}).")

        """
        INITIALIZE SCORE OBJECTS
        """

        scores_test_fold = np.zeros(X_test_fold.shape[0])
        alt_scores_fold = {}
        for alt_id in alt_test_data_splits.keys():
            alt_scores_fold[alt_id] = np.zeros(len(alt_test_data_splits[alt_id]))

        """
        TRAIN ENSEMBLE OF TREES
        """

        for i_tree in range(hyperparams_dict["n_ensemble"]):

            if i_tree % 10 == 0:
                print("   Network number:", i_tree)

            eval_set = [(X_train_fold, Y_train_fold), (X_val_fold, Y_val_fold)]

            bst_i = xgb.XGBClassifier(
                       n_estimators=hyperparams_dict["n_estimators"],
                       max_depth=hyperparams_dict["max_depth"],
                       learning_rate=hyperparams_dict["learning_rate"],
                       min_split_loss=hyperparams_dict["min_split_loss"],
                       max_delta_step=hyperparams_dict["max_delta_step"],
                       subsample=hyperparams_dict["subsample"],
                       early_stopping_rounds=hyperparams_dict["early_stopping_rounds"],
                       sampling_method=hyperparams_dict["sampling_method"],
                       tree_method="hist",
                       objective="binary:logistic",
                       random_state=seed * 1000 + i_tree,
                       n_jobs=1,
                       eval_metric="logloss")

            bst_i.fit(X_train_fold, Y_train_fold, sample_weight=w_train_fold,
                              eval_set=[(X_train_fold, Y_train_fold), (X_val_fold, Y_val_fold)],
                              sample_weight_eval_set=[w_train_fold, w_val_fold],
                              verbose=False)

            results_f = bst_i.evals_result()
            fold_histories[i_fold]["train"].append(results_f["validation_0"]["logloss"])
            fold_histories[i_fold]["val"].append(results_f["validation_1"]["logloss"])

            # accumulate scores across ensemble members
            scores_test_fold += bst_i.predict_proba(X_test_fold, iteration_range=(0, bst_i.best_iteration))[:, 1]
            for alt_id in alt_test_data_splits.keys():
                alt_scores_fold[alt_id] += bst_i.predict_proba(alt_test_data_splits[alt_id], iteration_range=(0, bst_i.best_iteration))[:, 1]

        # average over ensemble members; place SR and SB scores back in original data_samples order
        scores_test_fold /= hyperparams_dict["n_ensemble"]
        all_scores[fold_orig_idx] = scores_test_fold[:n_SR_test + n_SB_test]
        for alt_id in alt_test_data_splits.keys():
            alt_scores_fold[alt_id] /= hyperparams_dict["n_ensemble"]
        if X_template is not None:
            template_scores_acc += alt_scores_fold["template"]
        if X_grid is not None:
            grid_scores_acc += alt_scores_fold["grid"]

    # template/grid scores averaged across folds
    out = {"scores": all_scores}
    if X_template is not None:
        out["template_scores"] = template_scores_acc / num_folds
    if X_grid is not None:
        out["grid_scores"] = grid_scores_acc / num_folds
    if return_history:
        out["histories"] = fold_histories

    plot_bdt_losses(fold_histories)

    return out


def bdt_scores(data_samples, bkg_samples, middle_bin_indices, hyperparams_dict, X_template=None, X_grid=None, return_history=False, seed=1, train_frac=0.45, val_frac=0.1, test_frac=0.45):

    # Define SR and SB from data_samples using mass column (col 0) and middle_bin_indices as SR bin edges
    sr_mask     = (data_samples[:, 0] >= middle_bin_indices[0]) & (data_samples[:, 0] <= middle_bin_indices[-1])
    SR_features = data_samples[sr_mask,  1:]
    SB_features = data_samples[~sr_mask, 1:]
    SR_orig_idx = np.where(sr_mask)[0]
    SB_orig_idx = np.where(~sr_mask)[0]
    bkg_features = bkg_samples[:, 1:]

    alt_test_data_splits = {}
    if X_template is not None:
        alt_test_data_splits["template"] = X_template
    if X_grid is not None:
        alt_test_data_splits["grid"] = X_grid

    # shuffle before splitting
    SR_features, SR_orig_idx = shuffle(SR_features, SR_orig_idx, random_state=seed)
    bkg_features             = shuffle(bkg_features,              random_state=seed)

    # split SR and bkg into train / val / test
    n_SR  = len(SR_features)
    n_bkg = len(bkg_features)

    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-9, "train_frac + val_frac + test_frac must sum to 1"

    sr_train_end = int(n_SR  * train_frac)
    sr_val_end   = n_SR  - int(n_SR  * test_frac)
    bk_train_end = int(n_bkg * train_frac)
    bk_val_end   = n_bkg - int(n_bkg * test_frac)

    SR_train      = SR_features[:sr_train_end]
    SR_val        = SR_features[sr_train_end:sr_val_end]
    SR_test       = SR_features[sr_val_end:]
    SR_test_idx   = SR_orig_idx[sr_val_end:]

    bkg_train = bkg_features[:bk_train_end]
    bkg_val   = bkg_features[bk_train_end:bk_val_end]


    # SB is entirely in the test set (never trained on)
    X_test      = np.concatenate([SR_test, SB_features])
    test_orig_idx = np.concatenate([SR_test_idx, SB_orig_idx])
    n_SR_test   = len(SR_test)
    n_SB_test   = len(SB_features)

    X_train = np.concatenate([SR_train, bkg_train])
    Y_train = np.concatenate([np.ones(len(SR_train)), np.zeros(len(bkg_train))]).reshape(-1, 1)
    X_val   = np.concatenate([SR_val,   bkg_val])
    Y_val   = np.concatenate([np.ones(len(SR_val)),   np.zeros(len(bkg_val))  ]).reshape(-1, 1)

    """
    SORT THE WEIGHTS OUT
    """

    class_weight = {0: 1, 1: sum(Y_train == 0)[0] / sum(Y_train == 1)[0]}
    w_train = (class_weight[0] * (1.0 - Y_train) + class_weight[1] * Y_train).ravel()
    w_val   = (class_weight[0] * (1.0 - Y_val)   + class_weight[1] * Y_val  ).ravel()

    print(f"X train shape: {X_train.shape}, Y train shape: {Y_train.shape}, w train shape: {w_train.shape}.")
    print(f"X val shape: {X_val.shape}, Y val shape: {Y_val.shape}, w val shape: {w_val.shape}.")
    print(f"X test shape: {X_test.shape} (SR: {n_SR_test}, SB: {n_SB_test}).")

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

        bst_i = xgb.XGBClassifier(
                   n_estimators=hyperparams_dict["n_estimators"],
                   max_depth=hyperparams_dict["max_depth"],
                   learning_rate=hyperparams_dict["learning_rate"],
                   min_split_loss=hyperparams_dict["min_split_loss"],
                   max_delta_step=hyperparams_dict["max_delta_step"],
                   subsample=hyperparams_dict["subsample"],
                   early_stopping_rounds=hyperparams_dict["early_stopping_rounds"],
                   sampling_method=hyperparams_dict["sampling_method"],
                   tree_method="hist",
                   objective="binary:logistic",
                   random_state=seed * 1000 + i_tree,
                   n_jobs=1,
                   eval_metric="logloss")

        bst_i.fit(X_train, Y_train, sample_weight=w_train,
                          eval_set=[(X_train, Y_train), (X_val, Y_val)],
                          sample_weight_eval_set=[w_train, w_val],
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

    all_scores = np.zeros(len(data_samples))
    all_scores[test_orig_idx] = scores_test

    out = {"scores": all_scores}
    if X_template is not None:
        out["template_scores"] = alt_scores["template"]
    if X_grid is not None:
        out["grid_scores"] = alt_scores["grid"]
    if return_history:
        out["histories"] = histories

    plot_bdt_losses(histories)

    return out

def plot_bdt_losses(histories, save_path="/home/rmastand/poisson_likelihoods/bdt_losses.png"):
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
