import yaml

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score


def run_training_step(flow, optimizer, data_loader, device, epoch, num_cond_inputs, is_val_step=False):
    flow.eval() if is_val_step else flow.train()
    text_desc = "val" if is_val_step else "train"
    losses_total = []
    pbar = tqdm(data_loader, desc=f"     epoch {epoch} {text_desc} batches", leave=False)
    for x in pbar:
        if not is_val_step:
            optimizer.zero_grad()
        x = x.to(device).float()
        if num_cond_inputs > 0:
            x_data = x[:, :-num_cond_inputs]
            x_context = x[:, -num_cond_inputs:]
            dist = flow(x_context)
        else:
            x_data = x
            x_context = None
            dist = flow()
        # -----------------------------
        # Log likelihood loss
        # -----------------------------
        log_prob = dist.log_prob(x_data)
        total_loss = -log_prob.mean()
        if not is_val_step:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
            optimizer.step()
        losses_total.append(total_loss.item())
        pbar.set_postfix(loss=f"{total_loss.item():.3e}")

    metrics = {
        f"{text_desc}/total": np.mean(losses_total),
    }
    return metrics



def sample_from_flow(flow, N, x_context=None):
    flow.eval()
    with torch.no_grad():
        if x_context is not None:
            samples = []
            for _ in range(N):
                s = flow(x_context).sample()  # (M, D)
                samples.append(s)
            samples = torch.cat(samples, dim=0)  # (N*M, D)
            context_repeated = x_context.repeat(N, 1)  # (N*M, C)
            samples = np.hstack([
                samples.cpu().numpy(),
                context_repeated.cpu().numpy()
            ])

        else:
            samples = flow().sample((N,)).cpu().numpy()
        return samples


def discriminate_data_from_samples(
    data,
    samples,
    n_runs,
    config_file,
    plot_losses=False,
    device=None,
    val_size=0.3,
    plot_dir=None,
    verbose=False,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    with open(config_file, "r") as file:
        config_dict = yaml.safe_load(file)


    # ======================
    # Split data
    # ======================
    data_train, data_val = train_test_split(data, test_size=val_size, random_state=42)
    samples_train, samples_val = train_test_split(samples, test_size=val_size, random_state=42)


    X_train = np.vstack([data_train, samples_train])
    Y_train = np.vstack([np.zeros((data_train.shape[0], 1)), np.ones((samples_train.shape[0], 1))])
    X_val = np.vstack([data_val, samples_val])
    Y_val = np.vstack([np.zeros((data_val.shape[0], 1)), np.ones((samples_val.shape[0], 1))])

    auc_list = []
    best_epoch_list = []
    model_list = []

    # ======================
    # Training loop
    # ======================
    for i in range(n_runs):

        if verbose:
            print(f"On run {i+1} of {n_runs}...")

        bdt_params = config_dict["bdt_hyperparameters"]
        model = xgb.XGBClassifier(
            n_estimators=bdt_params["n_estimators"],
            max_depth=bdt_params["max_depth"],
            learning_rate=bdt_params["learning_rate"],
            subsample=bdt_params["subsample"],
            early_stopping_rounds=bdt_params["early_stopping_rounds"],
            objective="binary:logistic",
            random_state=i,
            eval_metric="logloss",
            device=str(device),
        )
        eval_set = [(X_train, Y_train), (X_val, Y_val)]
        model.fit(X_train, Y_train, eval_set=eval_set, verbose=False)
        best_epoch = model.best_iteration

        if plot_losses:
            results = model.evals_result()
            plt.figure()
            plt.plot(results["validation_0"]["logloss"], label="Train logloss")
            plt.plot(results["validation_1"]["logloss"], label="Val logloss")
            plt.xlabel("Iteration")
            plt.ylabel("Logloss")
            plt.title(f"BDT Run {i+1} Logloss")
            plt.legend()
            plt.savefig(f"{plot_dir}/losses_{i}.png")
            plt.show()
            plt.close()

    
        # Compute scores for this model
        loc_scores = model.predict_proba(X_val)[:, 1]
      

        auc = roc_auc_score(Y_val, loc_scores)
        #print(f"   auc={auc:.4f}")

        

        auc_list.append(auc)
        best_epoch_list.append(best_epoch)
        model_list.append(model)

    # ======================
    # Average scores over all models (ensemble)
    # ======================
    scores_list = []
    for model in model_list:
        scores_list.append(model.predict_proba(samples_val)[:, 1].reshape(-1, 1))
       

    loc_scores = np.mean(np.concatenate(scores_list, axis=1), axis=1)

    n_epochs_or_estimators = (
        config_dict["bdt_hyperparameters"]["n_estimators"]
    )

    return (
        np.mean(auc_list),
        np.std(auc_list),
        best_epoch_list,
        n_epochs_or_estimators,
        model_list,
        samples_val,  # unpreprocessed tensor for DNN
        loc_scores
    )



def get_mass_samples(SR_left, SR_right, n_SR_samples, popt, fit_function, log = False):

    obs = zfit.Space("mass_inv", limits=(SR_left, SR_right))
    class CustomPDF(zfit.pdf.ZPDF):
        _PARAMS = tuple([f"a{i}" for i in range(len(popt))])
        def _unnormalized_pdf(self, x):
            data = z.unstack_x(x)
            y = tf.zeros_like(data, dtype=tf.float64)  # match zfit dtype
            if log:
                y += tf.convert_to_tensor(fit_function(data.numpy(), *popt)/data.numpy(), dtype=tf.float64)
            else:
                y += tf.convert_to_tensor(fit_function(data.numpy(), *popt), dtype=tf.float64)
            return y
            
    extra_args = {f"a{i}":popt[i] for i in range(len(popt))}
    custom_pdf = CustomPDF(obs=obs, **extra_args)
    
    return custom_pdf.sample(n=n_SR_samples)["mass_inv"].numpy()
    
    