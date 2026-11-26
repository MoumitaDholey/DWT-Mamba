#!/usr/bin/env python
import argparse
import csv
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.manifold import TSNE
from sklearn.metrics import precision_score, recall_score, f1_score, roc_curve, precision_recall_curve, roc_auc_score, \
    confusion_matrix
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchcam.methods import SmoothGradCAMpp
# Grad-CAM imports
from torchcam.utils import overlay_mask
from torchvision import transforms, datasets
from torchvision.transforms.functional import to_pil_image
from tqdm import tqdm

# Configurable via environment variables
TRAIN_DIR   = os.getenv('TRAIN_DIR', '/media/maitreyamaity/Data/mamba-classifier/Data/val')
VAL_DIR     = os.getenv('VAL_DIR',   '/media/maitreyamaity/Data/mamba-classifier/Data/val')
TEST_DIR = os.getenv('TEST_DIR', '/media/maitreyamaity/Data/mamba-classifier/Data/test')

BATCH_SIZE  = int(os.getenv('BATCH_SIZE', '2'))
EPOCHS      = int(os.getenv('EPOCHS',     '2'))
LR          = float(os.getenv('LR',        '1e-4'))
SAVE_PATH   = os.getenv('SAVE_PATH',  'ModelS.pth')
LOG_CSV     = os.getenv('LOG_CSV',    'training_log.csv')
LOG_DIR     = os.getenv('LOG_DIR',    'runs/ModelS_experiment')
WORKERS     = min(int(os.getenv('WORKERS', os.cpu_count())), 40)
TEST_NAME   = "S"
MODEL_SAVE  = True

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from ModelDWTMamba import ModelDWTMamba as ModelDM

def setup_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

# Initialize CSV with macro and per-class headers
def init_csv(path, num_classes):
    f = open(path, mode='w', newline='')
    w = csv.writer(f)
    header = ['epoch', 'train_loss', 'val_loss', 'val_acc',
              'val_auc_macro', 'val_prec_macro', 'val_rec_macro', 'val_f1_macro']
    header += [f'prec_class_{i}' for i in range(num_classes)]
    header += [f'rec_class_{i}' for i in range(num_classes)]
    header += [f'f1_class_{i}' for i in range(num_classes)]
    header += [f'auc_class_{i}' for i in range(num_classes)]
    w.writerow(header)
    return f, w

# Main training loop
def main():
    # Print config
    print(f"TRAIN_DIR  : {TRAIN_DIR}")
    print(f"VAL_DIR    : {VAL_DIR}")
    print(f"TEST_DIR    : {TEST_DIR}")
    print(f"BATCH_SIZE : {BATCH_SIZE}")
    print(f"EPOCHS     : {EPOCHS}")
    print(f"LR         : {LR}")
    print(f"SAVE_PATH  : {SAVE_PATH}")
    print(f"LOG_CSV    : {LOG_CSV}")
    print(f"LOG_DIR    : {LOG_DIR}")
    print(f"TEST_NAME  : {TEST_NAME}")

    device = setup_device()
    print(f"Using device: {device}")
    num_gpu = torch.cuda.device_count()
    print(f"Detected {num_gpu} GPU(s)")

    os.makedirs(LOG_DIR, exist_ok=True)

    # Data transforms
    transforms_cfg = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(448),
            transforms.RandomHorizontalFlip(),
            transforms.Grayscale(1),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ]),
        'val': transforms.Compose([
            transforms.Resize((448, 448)),
            transforms.Grayscale(1),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
    }

    # Datasets and loaders
    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=transforms_cfg['train'])
    val_ds   = datasets.ImageFolder(VAL_DIR,   transform=transforms_cfg['val'])
    test_ds = datasets.ImageFolder(TEST_DIR, transform=transforms_cfg['val'])
    num_classes = len(train_ds.classes)

    csv_file, csv_writer = init_csv(LOG_CSV, num_classes)
    with open('class_indices.json', 'w') as f:
        json.dump({v: k for k, v in train_ds.class_to_idx.items()}, f, indent=4)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=WORKERS, pin_memory=True)

    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=WORKERS, pin_memory=True)
    # Model, optimizer, schedulers
    model = ModelDM(in_chans=1, num_classes=num_classes).to(device)
    if device.type == 'cuda' and num_gpu > 1:
        model = nn.DataParallel(model)
        print(f"Using DataParallel across {len(model.device_ids)} GPUs")

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler_plateau = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    scheduler_cosine  = CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler()
    early_stopper = EarlyStopping(patience=10, min_delta=0.001)
    writer = SummaryWriter(log_dir=LOG_DIR)

    best_metrics = {'acc': 0.0, 'auc': 0.0, 'prec': 0.0, 'rec': 0.0, 'f1': 0.0}
    best_conf_matrix = None

    for epoch in range(1, EPOCHS + 1):
        # Training
        model.train()
        train_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch [{epoch}/{EPOCHS}]"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type):
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
        avg_train = train_loss / len(train_loader)
        writer.add_scalar('Loss/train', avg_train, epoch)

        # Validation
        model.eval()
        val_loss = 0.0
        all_preds, all_labels, all_probs = [], [], []

        # Keep the first batch aside for GradCAM
        first_imgs, first_labels = None, None

        with torch.no_grad():
            for batch_idx, (imgs, labels) in enumerate(tqdm(val_loader, desc="Validation")):
                imgs, labels = imgs.to(device), labels.to(device)
                with torch.amp.autocast(device_type=device.type):
                    outputs = model(imgs)
                    val_loss += criterion(outputs, labels).item()
                    probs = torch.softmax(outputs, dim=1)
                all_probs.extend(probs.cpu().numpy())
                preds = outputs.argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

                # ------------- GradCAM visualization for first batch -------------
                if batch_idx == 0:
                    # stash first batch (on CPU) for GradCAM
                    first_imgs = imgs.cpu()
                    first_labels = labels.cpu()

        avg_val = val_loss / len(val_loader)
        scheduler_plateau.step(avg_val)
        scheduler_cosine.step()
        early_stopper(avg_val)

        # 2) Now generate GradCAM for that first batch (requires grad!)
        # --- now generate color GradCAM overlays for up to 4 samples ---
        for i in range(min(4, first_imgs.size(0))):
            input_i = first_imgs[i].unsqueeze(0).to(device)  # shape (1,1,H,W)
            gt = first_labels[i].item()

            # 1) extract CAM for this single image
            with SmoothGradCAMpp(model, target_layer="fuse.proj") as cam_extractor:
                out_i = model(input_i)
                pred = out_i.argmax(1).item()
                activation_map = cam_extractor(out_i.squeeze(0).argmax().item(), out_i)
                # activation_map: tensor shape (1,H,W)

            # Resize the CAM and overlay it
            img = input_i.squeeze(0).cpu().numpy()  # (1,H,W)
            gray = img.squeeze(0)
            gray = to_pil_image(gray)
            rgb = gray.convert('RGB')
            result = overlay_mask(rgb, to_pil_image(activation_map[0].squeeze(0), mode='F'), alpha=0.5)
            # Display it
            plt.imshow(result)
            plt.axis('off')
            plt.tight_layout()
            #plt.show()

            # 4) save
            filename = f"epoch{epoch:03d}_img{i}_gt{gt}_pred{pred}_cam.png"
            out_path = os.path.join(LOG_DIR, filename)
            plt.savefig(out_path, bbox_inches='tight', pad_inches=0)
            plt.close()

        print(f"[GradCAM] Saved colored overlays to {LOG_DIR}")



        # Compute metrics
        acc = np.mean(np.array(all_preds) == np.array(all_labels))
        prec = precision_score(all_labels, all_preds, average=None, zero_division=0)
        rec  = recall_score(all_labels, all_preds, average=None, zero_division=0)
        f1   = f1_score(all_labels, all_preds, average=None, zero_division=0)
        prec_macro = prec.mean()
        rec_macro  = rec.mean()
        f1_macro   = f1.mean()
        auc_macro  = roc_auc_score(np.eye(num_classes)[all_labels], np.array(all_probs), average='macro', multi_class='ovr')
        auc_per_class = [roc_auc_score((np.array(all_labels)==i).astype(int), np.array(all_probs)[:,i]) for i in range(num_classes)]

        # Track best epoch by AUC
        if auc_macro > best_metrics['auc']:
            best_metrics = {'acc': acc, 'auc': auc_macro,
                            'prec': prec_macro, 'rec': rec_macro, 'f1': f1_macro}
            best_conf_matrix = confusion_matrix(all_labels, all_preds)

        # Logging
        writer.add_scalar('Loss/val', avg_val, epoch)
        writer.add_scalar('Accuracy/val', acc, epoch)
        writer.add_scalar('AUC/val_macro', auc_macro, epoch)
        writer.add_scalar('Precision/val_macro', prec_macro, epoch)
        writer.add_scalar('Recall/val_macro', rec_macro, epoch)
        writer.add_scalar('F1/val_macro', f1_macro, epoch)
        for i in range(num_classes):
            writer.add_scalar(f'Precision/class_{i}', prec[i], epoch)
            writer.add_scalar(f'Recall/class_{i}', rec[i], epoch)
            writer.add_scalar(f'F1/class_{i}', f1[i], epoch)
            writer.add_scalar(f'AUC/class_{i}', auc_per_class[i], epoch)

        # Console output
        print(f"{TEST_NAME} - Epoch {epoch}/{EPOCHS} - Train: {avg_train:.4f}, Val: {avg_val:.4f}, "
              f"Acc: {acc:.4f}, AUC: {auc_macro:.4f}, Prec: {prec_macro:.4f}, "
              f"Rec: {rec_macro:.4f}, F1: {f1_macro:.4f}")

        # Save ROC and PR curves
        os.makedirs(LOG_DIR, exist_ok=True)
        plt.figure()
        for i in range(num_classes):
            fpr, tpr, _ = roc_curve((np.array(all_labels)==i).astype(int), np.array(all_probs)[:,i])
            plt.plot(fpr, tpr, label=f"Class {i} (AUC={auc_per_class[i]:.2f})")
        plt.plot([0,1],[0,1],'k--')
        plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title(f'ROC Epoch {epoch}')
        plt.legend(loc='lower right')
        plt.savefig(os.path.join(LOG_DIR, f'roc_epoch_{epoch}.png'))
        plt.close()

        plt.figure()
        for i in range(num_classes):
            pr, rc, _ = precision_recall_curve((np.array(all_labels)==i).astype(int), np.array(all_probs)[:,i])
            plt.plot(rc, pr, label=f"Class {i}")
        plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title(f'PR Epoch {epoch}')
        plt.legend(loc='lower left')
        plt.savefig(os.path.join(LOG_DIR, f'pr_epoch_{epoch}.png'))
        plt.close()

        # CSV logging
        row = [epoch, avg_train, avg_val, acc, auc_macro, prec_macro, rec_macro, f1_macro]
        row += prec.tolist() + rec.tolist() + f1.tolist() + auc_per_class
        csv_writer.writerow(row)
        csv_file.flush()

        # Checkpoint best accuracy
        if acc > best_metrics['acc']:
            best_metrics['acc'] = acc
            state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
            if MODEL_SAVE:
                torch.save(state, SAVE_PATH)
            print(f"New best model saved to {SAVE_PATH}")

        if early_stopper.early_stop:
            print("Early stopping triggered.")
            break

    # Final report
    print(f"\n{TEST_NAME} - VAL Best Metrics:")
    for k, v in best_metrics.items():
        print(f"{k.upper()}: {v:.4f}")
    print(f"\n{TEST_NAME} - VAL Best Confusion Matrix:")
    print(best_conf_matrix)
    # Save final report to a file
    report_path = "val_final_report.txt"
    report_path = os.path.join(LOG_DIR, report_path)
    with open(report_path, "w") as report_file:
        report_file.write(f"{TEST_NAME} - Best Metrics:\n")
        for k, v in best_metrics.items():
            report_file.write(f"{k.upper()}: {v:.4f}\n")
        report_file.write(f"\n{TEST_NAME} - Best Confusion Matrix:\n")
        report_file.write(np.array2string(best_conf_matrix, separator=', '))
    print(f"\nFinal val report saved to {report_path}")

    csv_file.close()
    writer.close()

    print(f"\nEvaluating on TEST dataset with best model: {TEST_NAME}")
    # Reload the best model for test-time evaluation
    #state = torch.load(SAVE_PATH, map_location=device) if os.path.exists(SAVE_PATH) else model.state_dict()
    #model.load_state_dict(state)
    model.eval()

    test_preds, test_labels, test_probs = [], [], []
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Testing"):
            imgs, labels = imgs.to(device), labels.to(device)
            with torch.amp.autocast(device_type=device.type):
                outputs = model(imgs)
                probs = torch.softmax(outputs, dim=1)
            test_probs.extend(probs.cpu().numpy())
            preds = outputs.argmax(dim=1)
            test_preds.extend(preds.cpu().numpy())
            test_labels.extend(labels.cpu().numpy())

    # Compute metrics
    test_acc = np.mean(np.array(test_preds) == np.array(test_labels))
    test_prec = precision_score(test_labels, test_preds, average=None, zero_division=0)
    test_rec = recall_score(test_labels, test_preds, average=None, zero_division=0)
    test_f1 = f1_score(test_labels, test_preds, average=None, zero_division=0)
    test_prec_macro = test_prec.mean()
    test_rec_macro = test_rec.mean()
    test_f1_macro = test_f1.mean()
    test_auc_macro = roc_auc_score(np.eye(num_classes)[test_labels], np.array(test_probs), average='macro',
                                   multi_class='ovr')
    test_auc_per_class = [roc_auc_score((np.array(test_labels) == i).astype(int), np.array(test_probs)[:, i]) for i in
                          range(num_classes)]
    test_conf_matrix = confusion_matrix(test_labels, test_preds)

    # Print Test Results
    print(f"\n===== {TEST_NAME} ::: TEST SET RESULTS =====")
    print(f"Test ACC:      {test_acc:.4f}")
    print(f"Test AUC_macro:{test_auc_macro:.4f}")
    print(f"Test Prec_macro:{test_prec_macro:.4f}")
    print(f"Test Rec_macro: {test_rec_macro:.4f}")
    print(f"Test F1_macro:  {test_f1_macro:.4f}")
    print("Test Confusion Matrix:\n", test_conf_matrix)

    # Optional: Save test results as a CSV
    test_csv_path = os.path.join(LOG_DIR, "test_results.csv")
    with open(test_csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['acc', 'auc_macro', 'prec_macro', 'rec_macro', 'f1_macro']
        header += [f'prec_class_{i}' for i in range(num_classes)]
        header += [f'rec_class_{i}' for i in range(num_classes)]
        header += [f'f1_class_{i}' for i in range(num_classes)]
        header += [f'auc_class_{i}' for i in range(num_classes)]
        writer.writerow(header)
        row = [test_acc, test_auc_macro, test_prec_macro, test_rec_macro, test_f1_macro]
        row += test_prec.tolist() + test_rec.tolist() + test_f1.tolist() + test_auc_per_class
        writer.writerow(row)
    print(f"{TEST_NAME}---Test metrics saved to {test_csv_path}")
    # Save confusion matrix as plain text
    cm_txt_path = os.path.join(LOG_DIR, "test_confusion_matrix.txt")
    with open(cm_txt_path, 'w') as f:
        f.write("Confusion Matrix (rows: True, cols: Predicted)\n")
        np.savetxt(f, test_conf_matrix, fmt='%d')
    print(f"Confusion matrix (txt) saved to {cm_txt_path}")

    # Gather features and labels
    feature_list, label_list = [], []

    model.eval()
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="t-SNE Extract"):
            imgs, labels = imgs.to(device), labels.to(device)
            # --- Extract features ---
            # Replace this with your actual feature extractor
            # E.g., if ModelDWTMamba returns features, use that
            if hasattr(model, "feature_extractor"):
                # e.g. features = model.feature_extractor(imgs)
                features = model.feature_extractor(imgs)
            else:
                # fallback: use penultimate layer output or adapt to your code
                features = model.avgpool(model.fuse(model.forward_features(imgs))).flatten(1)
            feature_list.append(features.cpu())
            label_list.extend(labels.cpu().numpy())

    features_all = torch.cat(feature_list, dim=0).numpy()  # (N, feature_dim)
    labels_all = np.array(label_list)

    # t-SNE computation
    print("Running t-SNE on test features...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=2000)
    tsne_result = tsne.fit_transform(features_all)  # (N, 2)

    # Visualization
    plt.figure(figsize=(8, 6))
    num_classes = len(np.unique(labels_all))
    for i in range(num_classes):
        idx = labels_all == i
        plt.scatter(tsne_result[idx, 0], tsne_result[idx, 1], label=f"Class {i}", alpha=0.7, s=20)
    plt.legend()
    # plt.title("t-SNE of Test Set Feature Embeddings")
    plt.xlabel("t-SNE-1")
    plt.ylabel("t-SNE-2")
    plt.tight_layout()
    plt.savefig(os.path.join(LOG_DIR, "tsne_testset.png"))
    plt.close()
    print(f"t-SNE plot saved to {LOG_DIR}/tsne_testset.png")



if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=str, default="S", help="Model suffix")
    parser.add_argument("--u", type=str, default="maitreya.maity", help="Username")

    args = parser.parse_args()
    model_name = args.m
    username = args.u
    # Override directories based on model_name
    if model_name == "OrganA":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/ssd_scratch/{}/data/OrganAMNIST/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/ssd_scratch/{}/data/OrganAMNIST/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/OrganAMNIST/test'.format(username))
    elif model_name == "OrganC":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/ssd_scratch/{}/data/OrganCMNIST/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/ssd_scratch/{}/data/OrganCMNIST/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/OrganCMNIST/test'.format(username))
    elif model_name == "OrganS":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/ssd_scratch/{}/data/OrganSMNIST/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/ssd_scratch/{}/data/OrganSMNIST/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/OrganSMNIST/test'.format(username))
    elif model_name == "Pneumonia":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/ssd_scratch/{}/data/PneumoniaMNIST/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/ssd_scratch/{}/data/PneumoniaMNIST/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/PneumoniaMNIST/test'.format(username))
    elif model_name == "Blood":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/ssd_scratch/{}/data/BloodMNIST/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/ssd_scratch/{}/data/BloodMNIST/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/BloodMNIST/test'.format(username))
    elif model_name == "Breast":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/home2/{}/cvmi/Data/BreastMNIST/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/home2/{}/cvmi/Data/BreastMNIST/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/BreastMNIST/test'.format(username))
    elif model_name == "Derma":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/ssd_scratch/{}/data/DermaMNIST/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/ssd_scratch/{}/data/DermaMNIST/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/DermaMNIST/test'.format(username))
    elif model_name == "Oct":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/ssd_scratch/{}/data/OCTMNIST/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/ssd_scratch/{}/data/OCTMNIST/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/OCTMNIST/test'.format(username))
    elif model_name == "Path":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/ssd_scratch/{}/data/PathMNIST/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/ssd_scratch/{}/data/PathMNIST/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/PathMNIST/test'.format(username))
    elif model_name == "Retina":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/home2/{}/cvmi/Data/RetinaMNIST/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/home2/{}/cvmi/Data/RetinaMNIST/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/RetinaMNIST/test'.format(username))

    elif model_name == "HyportCT":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/ssd_scratch/{}/data/hyport_CT/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/ssd_scratch/{}/data/hyport_CT/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/hyport_CT/test'.format(username))
    elif model_name == "HyportPET":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/home2/{}/cvmi/Data//hyport_pet/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/home2/{}/cvmi/Data//hyport_pet/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/hyport_pet/test'.format(username))
    elif model_name == "HyportBCT":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/ssd_scratch/{}/data/hyportb_CT/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/ssd_scratch/{}/data/hyportb_CT/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/hyportb_CT/test'.format(username))
    elif model_name == "HyportBPET":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/ssd_scratch/{}/data/hyportb_PET/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/ssd_scratch/{}/data/hyportb_PET/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/hyportb_PET/test'.format(username))
    elif model_name == "QinCT":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/ssd_scratch/{}/data/qin_CT/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/ssd_scratch/{}/data/qin_CT/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/qin_CT/test'.format(username))
    elif model_name == "QinPET":
        TRAIN_DIR = os.getenv('TRAIN_DIR', '/ssd_scratch/{}/data/qin_PET/train'.format(username))
        VAL_DIR = os.getenv('VAL_DIR', '/ssd_scratch/{}/data/qin_PET/val'.format(username))
        TEST_DIR = os.getenv('TEST_DIR', '/ssd_scratch/{}/data/qin_PET/test'.format(username))

    # Update test name for logging
    TEST_NAME = model_name
    SAVE_PATH = f"runs/Model{TEST_NAME}_experiment/Model-{TEST_NAME}.pth"
    LOG_CSV   = f"runs/Model{TEST_NAME}_experiment/training_log_Model{TEST_NAME}.csv"
    LOG_DIR   = f"runs/Model{TEST_NAME}_experiment"
    main()
