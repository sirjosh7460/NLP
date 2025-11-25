import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

# import wandb   
from model import GPT, GPTConfig
from utils import batch_iter, read_corpus
from vocab import Vocab


def get_lr_cosine_schedule_with_warmup(
    current_iteration: int,
    warmup_iters: int,
    lr_decay_iters: int,
    max_lr: float,
    min_lr: float,
) -> float:
    if current_iteration < warmup_iters:
        return max_lr * (current_iteration + 1) / (warmup_iters + 1)

    if current_iteration > lr_decay_iters:
        return min_lr

    decay_ratio = (current_iteration - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def configure_optimizer(model: GPT, train_config: dict) -> torch.optim.Optimizer:
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}

    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]

    optim_groups = [
        {"params": decay_params, "weight_decay": train_config["weight_decay"]},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    optimizer = torch.optim.AdamW(
        optim_groups, lr=train_config["lr"], betas=train_config["betas"]
    )

    return optimizer


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(0)
    np.random.seed(0)

    train_data = read_corpus(
        src_file_path=args.train_source_file,
        tgt_file_path=args.train_target_file,
        model_path=str(args.sentence_piece_model_file),
    )

    dev_data = read_corpus(
        src_file_path=args.dev_source_file,
        tgt_file_path=args.dev_target_file,
        model_path=str(args.sentence_piece_model_file),
    )

    vocab = Vocab.load(args.vocab_file)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    model_config = GPTConfig.from_yaml(args.model_config)
    model = GPT(model_config)

    if args.finetune_checkpoint_path:
        print(f"Load finetune checkpoint from {args.finetune_checkpoint_path}")
        state_dict = torch.load(args.finetune_checkpoint_path, map_location="cpu")
        model.load_state_dict(state_dict)

    print(model)
    model = model.to(device)

    train_config = yaml.safe_load(args.train_config.read_text())
    optimizer = configure_optimizer(model=model, train_config=train_config)

    max_iters = train_config["max_epoch"] * (
        len(train_data) // train_config["train_batch_size"]
    )
    warmup_iters = int(train_config["warmup_percent_iters"] * max_iters)
    lr_decay_iters = max_iters

    train_iter = 0
    report_loss = 0.0
    patience = train_config["patience"]
    best_val_loss = float("inf")

    # wandb removed — nothing needed here

    model.train()
    args.checkpoint_path.mkdir(parents=True, exist_ok=True)
    train_time = begin_time = time.time()

    epoch = 0

    while True:
        epoch += 1

        for src_sents, tgt_sents in batch_iter(
            train_data, batch_size=train_config["train_batch_size"], shuffle=True
        ):
            optimizer.zero_grad()

            inputs, targets = vocab.src.to_input_tensor(
                src_sents, tgt_sents, device=device
            )

            model_output = model(input_ids=inputs, targets=targets)
            loss = model_output.loss
            loss.backward()

            lr = (
                get_lr_cosine_schedule_with_warmup(
                    current_iteration=train_iter,
                    warmup_iters=warmup_iters,
                    lr_decay_iters=lr_decay_iters,
                    max_lr=train_config["lr"],
                    min_lr=train_config["min_lr"],
                )
                if train_config["decay_lr"]
                else train_config["lr"]
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            optimizer.step()

            report_loss += loss.item()

            if train_iter % train_config["log_every"] == 0 and train_iter > 0:
                avg_loss = report_loss / train_config["log_every"]
                print(
                    f"epoch {epoch}, iter {train_iter}, avg. loss {avg_loss:.3f}, "
                    f"lr {lr:.6f}, time elapsed {time.time() - begin_time:.2f} sec"
                )
                report_loss = 0.0
                train_time = time.time()

            if train_iter % train_config["valid_niter"] == 0 and train_iter > 0:
                model.eval()
                with torch.inference_mode():
                    val_loss = 0.0
                    num_batches = 0

                    for src_sents, tgt_sents in batch_iter(
                        dev_data, batch_size=train_config["dev_batch_size"]
                    ):
                        inputs, targets = vocab.src.to_input_tensor(
                            src_sents, tgt_sents, device=device
                        )
                        model_output = model(input_ids=inputs, targets=targets)
                        val_loss += model_output.loss.item()
                        num_batches += 1

                    val_loss /= num_batches
                    print(f"Validation loss: {val_loss:.3f}")

                if val_loss < best_val_loss:
                    print(f"New best model! Saving → {args.checkpoint_path}")
                    best_val_loss = val_loss

                    torch.save(
                        model.state_dict(),
                        str(Path(args.checkpoint_path, "nmt.model")),
                    )
                    torch.save(
                        optimizer.state_dict(),
                        str(Path(args.checkpoint_path, "nmt.model.optim")),
                    )
                    patience = train_config["patience"]

                else:
                    patience -= 1
                    print(f"Patience now {patience}")
                    if patience == 0:
                        print("Out of patience. Stopping training.")
                        return

                model.train()

            train_iter += 1

        if epoch == train_config["max_epoch"]:
            print("Reached max epochs!")
            return


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--train-config", type=Path, required=True)
    parser.add_argument("--train-source-file", type=Path, default=Path("..","multi30k_data","train.en"))
    parser.add_argument("--train-target-file", type=Path, default=Path("..","multi30k_data","train.fr"))
    parser.add_argument("--dev-source-file", type=Path, default=Path("..","multi30k_data","val.en"))
    parser.add_argument("--dev-target-file", type=Path, default=Path("..","multi30k_data","val.fr"))
    parser.add_argument("--vocab-file", type=Path, default=Path("vocab","vocab.json"))
    parser.add_argument("--sentence-piece-model-file", type=Path, default=Path("vocab","spm.model"))
    parser.add_argument("--checkpoint-path", type=Path, default=Path("models"))
    parser.add_argument("--finetune-checkpoint-path", type=Path, default=None)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
