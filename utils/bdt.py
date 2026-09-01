import numpy as np
import xgboost as xgb



# mean classifier score to density ratio
def score_to_ratio(scores):

    return scores / (1 - scores + 1e-9)


# ensemble of BDT classifiers: fit on train/val, return raw ensemble-mean scores on the test set plus optional template/grid sets and histories
def bdt_scores(X_train, Y_train, w_train, X_val, Y_val, w_val, X_test, hyperparams_dict, X_template=None, X_grid=None, return_history=False, seed=1):

    # running-sum ensemble means, so a 1e6-event toy holds no 1e6 x n_ensemble score array
    n_ensemble = hyperparams_dict["n_ensemble"]
    score_sum = np.zeros(X_test.shape[0])
    template_sum = np.zeros(X_template.shape[0]) if X_template is not None else None
    grid_sum = np.zeros(X_grid.shape[0]) if X_grid is not None else None

    # member histories, member 0 kept even when full histories are off
    histories = []
    member0_loss = None

    for i_tree in range(n_ensemble):

        # one ensemble member, seeded by trial seed and member index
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

        # accumulate ensemble-mean scores 
        best_range = (0, bst_i.best_iteration)
        score_sum += bst_i.predict_proba(X_test, iteration_range=best_range)[:, 1]
        if X_template is not None:
            template_sum += bst_i.predict_proba(X_template, iteration_range=best_range)[:, 1]
        if X_grid is not None:
            grid_sum += bst_i.predict_proba(X_grid, iteration_range=best_range)[:, 1]

        # train/val loss curves
        if i_tree == 0:
            member0_loss = bst_i.evals_result()
        if return_history:
            histories.append(bst_i.evals_result())

    # ensemble-mean scores on every scored set
    out = {"scores": score_sum / n_ensemble, "member0_loss": member0_loss}
    if X_template is not None:
        out["template_scores"] = template_sum / n_ensemble
    if X_grid is not None:
        out["grid_scores"] = grid_sum / n_ensemble
    if return_history:
        out["histories"] = histories

    return out
