import sys
import gc
import math
import os
import torch
import hydra
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.optim import AdamW
from torch.utils.data import DataLoader
from omegaconf import DictConfig

from comp_reasoning.models import MLPModel, EBMDiffModel, EBMSAT
from comp_reasoning.diffusion_models import PortableDiffusionModel
from comp_reasoning.data.sat import DimacsSATDataset
from comp_reasoning.schedulers import get_scheduler

sys.path.append('./comp_reasoning/diffusion')  # this is a quick fix
from comp_reasoning.diffusion.composable_diffusion.model_creation import (
    Sampler_create_gaussian_diffusion,
)


# Number of clauses the base (atomic) network takes as input.
# train_3sat learns a single-clause EBM, so this must stay 1; EBMSAT
# then groups a full formula into chunks of this size when composing.
INPUT_CLAUSES = 1


def load_pretrained_state_dict(path, device):
    state_dict = torch.load(path, map_location=device)
    # Finetuned composed checkpoints may use net.net.net.*; remap to atomic layout.
    for key in list(state_dict.keys()):
        if 'net.net.net' in key:
            new_key = key.replace('net.net.net', 'net.net')
            state_dict[new_key] = state_dict[key]
            del state_dict[key]
    return state_dict


@hydra.main(version_base=None, config_path="./configs", config_name="finetune_sat")
def experiment(params: DictConfig):
    device = params.device

    options = {"learn_sigma": False, "noise_schedule": "linear"}

    diffusion = Sampler_create_gaussian_diffusion(
        steps=params.num_steps,
        learn_sigma=options["learn_sigma"],
        noise_schedule=options["noise_schedule"],
        timestep_respacing=str(params.num_steps),
    )

    annealed_diffusion = Sampler_create_gaussian_diffusion(
        steps=params.annealed_steps,
        learn_sigma=options["learn_sigma"],
        noise_schedule=options["noise_schedule"],
    )

    N = 3  # 3-SAT problem

    train_dataset = DimacsSATDataset(params.train_folder, is_train=True)
    valid_dataset = DimacsSATDataset(params.valid_folder, is_train=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=params.batch_size,
        shuffle=False,
        collate_fn=train_dataset.collate_fn,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=params.batch_size,
        shuffle=False,
        collate_fn=valid_dataset.collate_fn,
    )

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Valid dataset size: {len(valid_dataset)}")

    mlp = MLPModel(
        params.num_steps,
        n_steps_annealed=params.annealed_steps,
        n_layers=params.model.n_layers,
        x_dim=2 * N,
        h_dim=params.model.h_dim,
        out_dim=1,
        emb_dim=params.model.emb_dim,
        widen=params.model.widen,
        annealed_landscape=params.annealed_landscape,
    )
    ebm_ = EBMDiffModel(mlp)
    atomic_model = PortableDiffusionModel(
        ebm_,
        diffusion,
        annealed_diffusion,
        annealed_landscape=params.annealed_landscape,
        contrastive=params.contrastive,
    ).to(device)

    state_dict = load_pretrained_state_dict(params.chk_pretrained, device)
    atomic_model.load_state_dict(state_dict)

    # Wrap the pretrained clause EBM and finetune under full-formula composition.
    ebm_model = EBMSAT(
        ebm_,
        batch_clauses=params.batch_clauses,
        num_clauses=INPUT_CLAUSES,
    )
    model = PortableDiffusionModel(
        ebm_model,
        diffusion,
        annealed_diffusion,
        annealed_landscape=params.annealed_landscape,
        contrastive=params.contrastive,
    ).to(device).train()

    optimizer = AdamW(model.parameters(), lr=params.optimizer.lr)
    scheduler = get_scheduler(optimizer, params)

    suffixes = [
        '_diffusion' if params.diffusion else '',
        '_annealed' if params.annealed_landscape else '',
        '_contrastive' if params.contrastive else '',
    ]
    os.makedirs(params.output_folder, exist_ok=True)
    model_path = f"{params.output_folder}/fine_3_sat{''.join(suffixes)}.pk"

    best_val_loss = math.inf
    loss_train, loss_val = [], []

    for epoch in range(params.epochs):
        train_metrics = run_epoch(
            model, train_loader, optimizer, device,
            is_train=True, params=params,
            diffusion=diffusion, annealed_diffusion=annealed_diffusion,
        )
        val_metrics = run_epoch(
            model, valid_loader, optimizer, device,
            is_train=False, params=params,
            diffusion=diffusion, annealed_diffusion=annealed_diffusion,
        )

        train_loss = train_metrics['loss']
        val_loss = val_metrics['loss']
        loss_train.append(train_loss)
        loss_val.append(val_loss)

        print(
            f"Epoch {epoch} - Train Loss: {train_loss:.4f} "
            f"(MSE: {train_metrics['mse']:.4f}, Energy: {train_metrics['energy']:.4f}), "
            f"Val Loss: {val_loss:.4f} "
            f"(MSE: {val_metrics['mse']:.4f}, Energy: {val_metrics['energy']:.4f})"
        )
        scheduler.step(epoch)

        if val_loss < best_val_loss:
            print(f"Saving best model at epoch {epoch} to {model_path}")
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_path)

        os.makedirs('comp_reasoning/out', exist_ok=True)
        plt.plot(loss_train, label='train')
        plt.plot(loss_val, label='val')
        plt.legend()
        plt.savefig('comp_reasoning/out/fine_3sat_loss.png')
        plt.close()


def run_epoch(model, loader, optimizer, device, is_train, params, diffusion, annealed_diffusion):
    model.train() if is_train else model.eval()
    total_loss, total_mse, total_energy, count = 0.0, 0.0, 0.0, 0

    for clause, mask_clause, target, mask_var, neg in tqdm(loader):
        target = target.clone()
        target[target < 0] = 0
        target[target > 0] = 1

        for j in range(len(clause)):
            clause[j] = clause[j].to(device)
        mask_clause = mask_clause.to(device)
        mask_var = mask_var.to(device)

        timesteps = torch.randint(
            0, len(diffusion.betas) - 1, (target.shape[0],), device=device
        )
        timesteps_annealed = torch.randint(
            0, len(annealed_diffusion.betas) - 1, (target.shape[0],), device=device
        )

        target = target.float().to(device)
        neg = neg.float().to(device)

        if is_train:
            model.zero_grad()

        loss_mse, loss_energy = model.loss(
            target,
            timesteps,
            timesteps_annealed,
            x_initial=clause,
            x_0_neg=neg,
            mask=mask_var,
            mask_clause=mask_clause,
        )

        loss = 0.0
        if params.diffusion:
            loss += loss_mse
        if params.contrastive:
            loss += loss_energy * params.contrastive_loss_scale

        if is_train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        total_mse += loss_mse.item()
        total_energy += loss_energy.item() * params.contrastive_loss_scale
        count += 1

        if not is_train:
            with torch.no_grad():
                loss.detach()
                target.detach()
                loss_energy.detach()
            torch.cuda.empty_cache()
            gc.collect()

    return {
        'loss': total_loss / count,
        'mse': total_mse / count,
        'energy': total_energy / count,
    }


if __name__ == "__main__":
    experiment()
