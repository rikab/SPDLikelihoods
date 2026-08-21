import numpy as np
import matplotlib.pyplot as plt
import zuko
import torch
import argparse
from pathlib import Path
import pickle

from utils.flow import discriminate_data_from_samples, run_training_step, sample_from_flow, get_mass_samples
from utils.stats import curve_fit_m_inv, poly_background

parser = argparse.ArgumentParser()
parser.add_argument("--ZUKO_ID", type=str, default="MAF", help="Zuko model ID")
parser.add_argument("--HIDDEN_FEATURES", type=str, default="32,32,32", help="Zuko model ID")
parser.add_argument("--TRANSFORMS", type=int, default=5, help="Zuko model ID")
parser.add_argument("--BATCH_SIZE", type=int, default=256, help="Zuko model ID")
parser.add_argument("--LEARNING_RATE", type=float, default=1e-3, help="Zuko model ID")
parser.add_argument("--NUM_EPOCHS",  type=int, default=1, help="Number of generated samples per reference row")
parser.add_argument("--OVERSAMPLE",  type=int, default=1, help="Number of generated samples per reference row")
parser.add_argument("--NUM_BDTS", type=int, default=5, help="Zuko model ID")
parser.add_argument("--SEED", type=int, default=1, help="Zuko model ID")
parser.add_argument("--NUM_SR_BINS", type=int, default=15, help="Zuko model ID")

parser.add_argument("--MU", type=str, default="0", help="mu value")
parser.add_argument("--TRIAL", type=int, default=0, help="trial index")
parser.add_argument("--B", type=str, default="10000", help="mu value")


parser.add_argument("--TRAIN", action="store_true", help="Zuko model ID")
parser.add_argument("--EVAL", action="store_true", help="Zuko model ID")
parser.add_argument("--UNBLIND", action="store_true", help="Zuko model ID")


args = parser.parse_args()


UNBLIND = args.UNBLIND

features_to_plot = ["mj1", "mj2-mj1", "tau21j1", "tau21j2", "mjj"]
NUM_FEATURES = 4
NUM_COND_INPUTS = 1

device = torch.device( "cuda" if torch.cuda.is_available() else "cpu")
print( "Using device: " + str( device ), flush=True)


data_dir = f"/pscratch/sd/r/rmastand/dimuonAD/lhco_studies/data/B_{args.B}/mu_{args.MU}/trial_{args.TRIAL}/"
models_dir = f"{data_dir}/seed{args.SEED}"
Path(models_dir).mkdir(parents=True, exist_ok=True)

# save the flow configs to the models dir
with open(f"{models_dir}/flow_configs.txt", "w") as f:
    f.write(f"ZUKO_ID: {args.ZUKO_ID}\n")
    f.write(f"HIDDEN_FEATURES: {args.HIDDEN_FEATURES}\n")
    f.write(f"TRANSFORMS: {args.TRANSFORMS}\n")
    f.write(f"BATCH_SIZE: {args.BATCH_SIZE}\n")
    f.write(f"LEARNING_RATE: {args.LEARNING_RATE}\n")
    f.write(f"NUM_EPOCHS: {args.NUM_EPOCHS}\n")
    f.write(f"OVERSAMPLE: {args.OVERSAMPLE}\n")
    f.write(f"NUM_BDTS: {args.NUM_BDTS}\n")
    f.write(f"SEED: {args.SEED}\n")


# LOAD IN DATA

flow_train_data_bkg = np.load(f"{data_dir}/bkg_samples_SB.npy")
flow_train_data_sig = np.load(f"{data_dir}/sig_samples_SB.npy")
flow_train_data = np.concatenate([flow_train_data_bkg, flow_train_data_sig])

if UNBLIND:
    SR_data_bkg = np.load(f"{data_dir}/bkg_samples_SR.npy")
    SR_data_sig = np.load(f"{data_dir}/sig_samples_SR.npy")
    SR_data = np.concatenate([SR_data_bkg, SR_data_sig])


# fig, ax = plt.subplots(1, len(features_to_plot), figsize = (24, 4))
# for i, f in enumerate(features_to_plot):
#     ax[i].hist(flow_train_data[:,i], bins = 100, histtype = "step", label = "bkg SR", density = True)
#     ax[i].hist(SR_data[:,i], bins = 100, histtype = "step", label = "bkg SB", density = True)
 
#     ax[i].set_xlabel(f)
#     ax[i].set_ylabel("Density")
# plt.legend()
# plt.show()


# PREPROCESS

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split


X_train, X_val = train_test_split(flow_train_data, test_size = 0.2)
std_scaler = StandardScaler()
mm_scaler = MinMaxScaler()

X_train_pp = np.zeros_like(X_train)
X_val_pp = np.zeros_like(X_val)

# standard scale all but the last feature, minmaxscale the last feature
X_train_pp[:,:-1] = std_scaler.fit_transform(X_train[:,:-1])
X_val_pp[:,:-1] = std_scaler.transform(X_val[:,:-1])

X_train_pp[:,-1] = mm_scaler.fit_transform(X_train[:,-1].reshape(-1,1)).reshape(-1,)
X_val_pp[:,-1] = mm_scaler.transform(X_val[:,-1].reshape(-1,1)).reshape(-1,)

if UNBLIND:
    SR_data_pp = np.zeros_like(SR_data)
    SR_data_pp[:,:-1] = std_scaler.transform(SR_data[:,:-1])
    SR_data_pp[:,-1] = mm_scaler.transform(SR_data[:,-1].reshape(-1,1)).reshape(-1,)


pickle.dump(std_scaler, open(f"{models_dir}/feature_scaler", "wb"))
pickle.dump(mm_scaler, open(f"{models_dir}/mass_scaler", "wb"))



# fig, ax = plt.subplots(1, len(features_to_plot), figsize = (24, 4))
# for i, f in enumerate(features_to_plot):
#     ax[i].hist(X_train_pp[:,i], bins = 100, histtype = "step", label = "bkg SR", density = True)
#     ax[i].hist(X_val_pp[:,i], bins = 100, histtype = "step", label = "bkg SB", density = True)
#     ax[i].hist(SR_data_pp[:,i], bins = 100, histtype = "step", label = "bkg extra", density = True)
 
#     ax[i].set_xlabel(f)
#     ax[i].set_ylabel("Density")
# plt.legend()
# plt.show()


hidden_features = [int(x) for x in args.HIDDEN_FEATURES.split(",")]
# choose flow model
if args.ZUKO_ID == "NSF":
    flow = zuko.flows.NSF(NUM_FEATURES, NUM_COND_INPUTS, transforms=args.TRANSFORMS, hidden_features=hidden_features).to(device)
elif args.ZUKO_ID == "MAF":
    flow = zuko.flows.MAF(NUM_FEATURES, NUM_COND_INPUTS, transforms=args.TRANSFORMS, hidden_features=hidden_features).to(device)
elif args.ZUKO_ID == "NCSF":
    flow = zuko.flows.NCSF(NUM_FEATURES, NUM_COND_INPUTS, transforms=args.TRANSFORMS, hidden_features=hidden_features).to(device)
elif args.ZUKO_ID == "SOSPF":
    flow = zuko.flows.SOSPF(NUM_FEATURES, NUM_COND_INPUTS, transforms=args.TRANSFORMS, hidden_features=hidden_features, degree=DEGREE, polynomials=POLYNOMIALS).to(device)
elif args.ZUKO_ID == "UNAF":
    flow = zuko.flows.UNAF(NUM_FEATURES, NUM_COND_INPUTS, transforms=args.RANSFORMS, hidden_features=hidden_features).to(device)
elif args.ZUKO_ID == "CNF":
    flow = zuko.flows.CNF(NUM_FEATURES, NUM_COND_INPUTS, hidden_features=hidden_features, freqs=FREQS).to(device)
else:
    print("ERROR: Unknown args.ZUKO_ID")


    
    
if args.TRAIN: 
    
    print(f"Train data has shape {X_train_pp.shape}.")
    print(f"Val data has shape {X_val_pp.shape}.")
    
    train_loader = torch.utils.data.DataLoader(X_train_pp, batch_size=args.BATCH_SIZE, shuffle=True, num_workers = 0, pin_memory = True)
    val_loader = torch.utils.data.DataLoader(X_val_pp, batch_size=args.BATCH_SIZE, shuffle=False, num_workers = 0, pin_memory = True)
    
    
    # Train to maximize the log-likelihood
    optimizer = torch.optim.Adam(flow.parameters(), lr=args.LEARNING_RATE)
    
    
    # %%
    losses_train, losses_val = [], []
    best_val_loss = 1e10
    start_epoch = 0
    
    
    for k in range(start_epoch, args.NUM_EPOCHS):
    
        train_losses = run_training_step(flow, optimizer, train_loader, device, k, NUM_COND_INPUTS, is_val_step=False)
    
        with torch.no_grad():
            val_losses = run_training_step(flow, optimizer, val_loader, device, k, NUM_COND_INPUTS, is_val_step=True)
    
        losses_train.append(train_losses["train/total"])
        losses_val.append(val_losses["val/total"])
        
        if val_losses["val/total"] < best_val_loss:
            best_val_loss = val_losses["val/total"]
            best_ckpt_path = f"{models_dir}/best_model.pt"
            torch.save(
                {
                    "epoch": k,
                    "model_state_dict": flow.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_losses["val/total"],
                },
                best_ckpt_path,
            )
    
       
    
    plt.figure()
    plt.plot(losses_train, label = "train")
    plt.plot(losses_val, label = "val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(f"{models_dir}/loss.png")
    plt.close()


if args.EVAL:
    # load in the best model
    best_ckpt = torch.load(f"{models_dir}/best_model.pt", weights_only=False)
    flow.load_state_dict(best_ckpt["model_state_dict"])
    flow.eval()
    
    # draw SB samples
    print("Drawing SB samples...")
    
    with torch.no_grad():
    
        if NUM_COND_INPUTS > 0:
            x_plot_context = torch.tensor(X_val_pp, device=device, dtype=torch.float32,)[:, -NUM_COND_INPUTS:]
            samples = sample_from_flow(flow, N=args.OVERSAMPLE, x_context=x_plot_context if NUM_COND_INPUTS > 0 else None)
        else:
            samples = sample_from_flow(flow, N=args.OVERSAMPLE * len(x_plot))
    
    samples[:,:-1] = std_scaler.inverse_transform(samples[:,:-1])
    samples[:,-1] = mm_scaler.inverse_transform(samples[:,-1].reshape(-1,1)).reshape(-1,)
    
    fig, ax = plt.subplots(1, len(features_to_plot), figsize = (24, 4))
    for i, f in enumerate(features_to_plot):
        ax[i].hist(X_train[:,i], bins = 100, histtype = "step", label = "SB train", density = True)
        ax[i].hist(X_train[:,i], bins = 100, histtype = "step", label = "SB val", density = True)
        ax[i].hist(samples[:,i], bins = 100, histtype = "step", label = "SB samples", density = True)
        ax[i].set_xlabel(f)
        ax[i].set_ylabel("Density")
    plt.legend()
    plt.savefig(f"{models_dir}/SB_samples.png")
    plt.close()
    
    # train a BDT to discriminate SB data from SB samples
    tmp = discriminate_data_from_samples(
        X_val,
        samples,
        args.NUM_BDTS,
        "configs/bdt.yml",
        plot_losses=False,
        device=None,
        val_size=0.2,
        plot_dir=models_dir,
        verbose=False,)
    
    importances = np.array([bdt.feature_importances_ for bdt in tmp[4]])
    mean_importance = importances.mean(axis=0)
    std_importance = importances.std(axis=0)

    if (tmp[0] > 0.55) or (tmp[0] < 0.45):
        print(f"ERROR: BDT AUC is too bad")
        exit()
    # save out stats to a text file
    with open(f"{models_dir}/bdt_stats.txt", "w") as f:
        f.write(f"mean auc: {tmp[0]:.4f}\n")
        f.write(f"std auc: {tmp[1]:.4f}\n")
        f.write(f"best epoch list: {tmp[2]}\n")
    
        for i, (mean, std) in enumerate(zip(mean_importance, std_importance)):
            label = f"Feature {i}"
            f.write(f"{label}: {mean:.4f} ± {std:.4f}\n")

    np.save(f"{models_dir}/SB_samples", samples)
    
        
    
    
    
    # draw SR samples
    print("Drawing SR samples...")
    
    
    # binning information
    BAND_INFO = np.array([2900, 3300, 3700, 4100]).reshape(-1,1)
    BAND_INFO_PP = mm_scaler.transform(BAND_INFO)
    SB_LEFT_pp, SR_LEFT_pp, SR_RIGHT_pp, SB_RIGHT_pp = BAND_INFO_PP.reshape(-1,)
    bin_width = (SR_RIGHT_pp - SR_LEFT_pp) / args.NUM_SR_BINS

    bins = np.arange(SB_LEFT_pp, SB_RIGHT_pp + bin_width, bin_width)
    bins_SR = np.arange(SR_LEFT_pp, SR_RIGHT_pp + bin_width, bin_width)
    bin_centers = 0.5*(bins[1:] + bins[:-1])
    bin_centers_SR = 0.5*(bins_SR[1:] + bins_SR[:-1])

    data_to_fit = np.concatenate([X_train_pp, X_val_pp])



    popt = curve_fit_m_inv(data_to_fit[:,-1], None, SR_LEFT_pp, SR_RIGHT_pp, SB_LEFT_pp, SB_RIGHT_pp, bin_width, N_lambda = 5)
    SB_fit = poly_background(popt, bin_centers)

    # now draw the samples
    N_SR_samples = int(args.OVERSAMPLE*np.sum(poly_background(popt, bin_centers_SR))/ 5)  # ASSUME THAT WE ALWAYS HAVE 5 FLOW MODELS
    print(f"Drawing {N_SR_samples} mass samples (oversampling by {args.OVERSAMPLE})...")
    mass_samples = get_mass_samples(SR_LEFT_pp, SR_RIGHT_pp, N_SR_samples, popt, poly_background).reshape(-1,1)

    plt.figure()
    plt.hist(data_to_fit[:,-1], bins = bins, histtype = "step", label = "SR data")
    plt.hist(mass_samples, bins = bins, histtype = "step", label = "SR samples")
    plt.plot(bin_centers, SB_fit, label="SB fit")
    plt.xlabel("m [preprocessed]")
    plt.ylabel("counts")
    plt.legend()
    plt.savefig(f"{models_dir}/mass_fit_result_oversample{args.OVERSAMPLE}.png")
    plt.show()
    
    
    with torch.no_grad():
    
        if NUM_COND_INPUTS > 0:
            x_plot_context = torch.tensor(mass_samples, device=device, dtype=torch.float32,)[:, -NUM_COND_INPUTS:]
            samples = sample_from_flow(flow, N=args.OVERSAMPLE, x_context=x_plot_context if NUM_COND_INPUTS > 0 else None)
        else:
            samples = sample_from_flow(flow, N=args.OVERSAMPLE * len(x_plot))
    
    samples[:,:-1] = std_scaler.inverse_transform(samples[:,:-1])
    samples[:,-1] = mm_scaler.inverse_transform(samples[:,-1].reshape(-1,1)).reshape(-1,)
    
    fig, ax = plt.subplots(1, len(features_to_plot), figsize = (24, 4))
    for i, f in enumerate(features_to_plot):
        if UNBLIND:
            ax[i].hist(SR_data[:,i], bins = 100, histtype = "step", label = "SR data", density = True)
        ax[i].hist(samples[:,i], bins = 100, histtype = "step", label = "SR samples", density = True)
        ax[i].set_xlabel(f)
        ax[i].set_ylabel("Density")
    plt.legend()
    plt.savefig(f"{models_dir}/SR_samples_oversample{args.OVERSAMPLE}.png")
    plt.close()

    np.save(f"{models_dir}/SR_samples_oversample{args.OVERSAMPLE}", samples)
    
    print("All done!")