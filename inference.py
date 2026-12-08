# Copyright 2026 CBICA
#
# Author: Spiros Maggioros
#
# Licenced under CBICA's non-Commercial Software Agreement:
# https://www.med.upenn.edu/cbica/software-agreement-non-commercial.html

import argparse
import json
import os
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from Brain2Vec.dataloader.loader import (
    NiftiLoader,
    create_attentive_classifier_dataloaders,
)
from Brain2Vec.models.attentive_pooler import AttentiveClassifier, ep_classifier
from Brain2Vec.models.brain2vec import (
    brain2vec_base_patch8_dec512d8b,
    brain2vec_huge_patch8_dec512d8b,
    brain2vec_large_patch8_dec512d8b,
)
from Brain2Vec.models.utils import load_brain2vec
from Brain2Vec.models.vit import vit_base_patch8, vit_huge_patch8, vit_large_patch8
from Brain2Vec.trainer.utils import load_weights
from Brain2Vec.trainer.vit_finetune import train as attentive_pooling_trainer


def brain2vec_models() -> dict:
    return {
        "brain2vec_base": brain2vec_base_patch8_dec512d8b,
        "brain2vec_large": brain2vec_large_patch8_dec512d8b,
        "brain2vec_huge": brain2vec_huge_patch8_dec512d8b,
    }


def vit_models() -> dict:
    return {
        "vit_base": vit_base_patch8,
        "vit_large": vit_large_patch8,
        "vit_huge": vit_huge_patch8,
    }


def test_dataloader(in_dir: str) -> DataLoader:
    single_loader = NiftiLoader(
        mode="inference",
        in_dir=in_dir,
        augmentation=False,
    )
    dataloader = DataLoader(
        single_loader,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        prefetch_factor=2,
        pin_memory=False,
    )

    return dataloader


@torch.no_grad()  # type: ignore
def run_brain2vec_inference(args: Any) -> None:
    torch.manual_seed(42)
    if args.device == "cuda":
        torch.cuda.manual_seed(42)

    model_class = brain2vec_models()[args.model]
    if len(args.model_weights) == 0:
        model = load_brain2vec(
            repo_id="cbica/Brain2Vec",
            weights_filename="brain2vec.safetensors",
            model_class=model_class,
            model_kwargs={"img_size": args.img_size},
            device=args.device,
        )
    else:
        model = model_class(img_size=args.img_size)
        load_weights(model, args.model_weights, args.device)

    dataloader = test_dataloader(args.in_dir)

    model.eval()

    out_features = {}
    for imgs, mrids in tqdm(dataloader):
        imgs = imgs.to(args.device)
        imgs = imgs.float()

        with torch.autocast(device_type=args.device):
            features, _, _ = model.forward_encoder(imgs, mask_ratio=0.0)
        features = features[:, 0, :].float()
        for i in range(len(mrids)):
            out_features[mrids[i]] = features[i].cpu().tolist()

    with open(args.out_json, "w") as f:
        json.dump(out_features, f)

    print(f"Inference results saved to {args.out_json} successfully!")


def run_brain2vec_attentive_probing(args: Any) -> None:
    torch.manual_seed(42)
    if args.device == "cuda":
        torch.cuda.manual_seed(42)
    model_class = brain2vec_models()[args.model]
    if len(args.model_weights) == 0:
        model = load_brain2vec(
            repo_id="cbica/Brain2Vec",
            weights_filename="brain2vec.safetensors",
            model_class=model_class,
            model_kwargs={"img_size": args.img_size},
            device=args.device,
        )
    else:
        model = model_class(img_size=args.img_size)
        load_weights(model, args.model_weights, args.device)

    dataloader = test_dataloader(args.in_dir)

    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    mrids, features = [], []
    with torch.no_grad():
        for img, mrid in tqdm(dataloader):
            img = img.to(args.device)
            img = img.float()

            with torch.autocast(device_type=args.device):
                feature, _, _ = model.forward_encoder(img, mask_ratio=0.0)
            features.extend(feature[:, 1:, :].float().cpu().numpy())
            mrids.extend([str(m) for m in mrid])
    features = np.array(features)
    mrids = np.array(mrids)
    if args.shuffle:
        shuffled_indices = np.arange(len(mrids))
        np.random.shuffle(shuffled_indices)
        mrids = mrids[shuffled_indices]
        features = features[shuffled_indices]

    train_dataloader, eval_dataloader = create_attentive_classifier_dataloaders(
        label_dict_csv=args.label_dict,
        target=args.target,
        mrids=mrids,
        features=features,
        batch_size=args.batch_size,
        stratify=args.stratify,
    )

    if args.mode == "binary":
        loss_fn = torch.nn.BCEWithLogitsLoss()
    elif args.mode == "multiclass":
        loss_fn = torch.nn.CrossEntropyLoss()
    else:
        loss_fn = torch.nn.L1Loss(reduction="mean")

    if args.probing_type == "ep":
        attentive_classifier = ep_classifier(
            dim=768,
            num_queries=args.num_queries,
            num_classes=args.num_classes,
            attn_drop=args.attn_drop,
            proj_drop=args.proj_drop,
        ).to(args.device)
    else:
        attentive_classifier = AttentiveClassifier(
            dim=768,
            num_classes=args.num_classes,
            num_heads=args.num_heads,
            depth=args.depth,
        ).to(args.device)
    optimizer = torch.optim.AdamW(
        attentive_classifier.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    attentive_pooling_trainer(
        model=attentive_classifier,
        model_without_ddp=attentive_classifier,
        distributed=False,
        mode=args.mode,
        train_dataloader=train_dataloader,
        test_dataloader=eval_dataloader,
        optimizer=optimizer,
        mixup_fn=None,
        loss_fn=loss_fn,
        epochs=args.epochs,
        patience=args.epochs,
        num_classes=None if args.mode == "regression" else args.num_classes,
        device=args.device,
        _save_model=False,
        verbose=True,
    )

    attentive_classifier.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(features), args.batch_size):
            x = (
                torch.from_numpy(features[i : i + args.batch_size])
                .float()
                .to(args.device)
            )
            with torch.autocast(device_type=args.device):
                logits = attentive_classifier(x)
            logits = logits.float()
            if args.mode == "binary":
                y_pred = (torch.sigmoid(logits) > 0.5).long()
            elif args.mode == "multiclass":
                y_pred = logits.argmax(dim=-1)
            else:
                y_pred = logits.squeeze(-1)
            preds.extend(y_pred.cpu().tolist())

    pd.DataFrame({"MRID": mrids, "Prediction": preds}).to_csv(
        "attentive_pooling_preds.csv", index=False
    )


@torch.no_grad()  # type: ignore
def run_vit_inference(args: Any) -> None:
    torch.manual_seed(42)
    model_class = vit_models()[args.model]
    if len(args.model_weights) == 0:
        model = load_brain2vec(
            repo_id="cbica/Brain2Vec",
            weights_filename="vit_ba_finetuned.safetensors",
            model_class=model_class,
            model_kwargs={
                "img_size": args.img_size,
                "num_classes": int(args.num_classes),
            },
            device=args.device,
        )
    else:
        model = model_class(img_size=args.img_size, num_classes=int(args.num_classes))
        load_weights(model, args.model_weights, args.device)

    if args.out_json == "":
        args.out_json = None

    dataloader = test_dataloader(args.in_dir)

    model.eval()

    y_preds, all_mrids = [], []
    out_features = []

    for imgs, mrids in tqdm(dataloader):
        imgs = imgs.to(args.device)
        imgs = imgs.float()

        with torch.autocast(device_type=args.device):
            if args.out_json:
                _features = model.forward_features(imgs)
                _features = _features[:, 0, :].float()
                _features = _features.cpu().tolist()
                out_features.extend(_features)
            y_pred = model(imgs)

        if args.mode == "binary":
            y_pred = (torch.sigmoid(y_pred) > 0.5).float()
        if args.mode == "multiclass":
            _, y_pred = y_pred.topk(1)
            y_pred = y_pred.squeeze(dim=-1)

        y_pred = y_pred.cpu().tolist()
        if isinstance(mrids, (list, tuple)):
            for mrid, pred in zip(mrids, y_pred):
                y_preds.append(pred)
                all_mrids.append(mrid)
        else:
            y_preds.append(y_pred)
            all_mrids.append(mrids)

    inference_res = pd.DataFrame(
        {
            "MRID": all_mrids,
            "Prediction": y_preds,
        }
    )

    if args.out_json:
        assert len(out_features) != 0
        with open(args.out_json, "w") as f:
            json.dump(out_features, f, indent=4)
        print(f"Embeddings saved to {args.out_json} successfully!")

    output_dir = os.path.dirname(args.out_csv)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    inference_res.to_csv(args.out_csv, index=False)
    print(f"Inference results saved to {args.out_csv} successfully!")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="inference",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    brain2vec_inference = subparsers.add_parser(
        "brain2vec_inference", help="Select brain2vec inference"
    )

    brain2vec_inference.add_argument(
        "--img_size",
        type=int,
        required=True,
        help="Image input size. We usually resize to (128, 128, 128) so --img_size=128",
    )

    brain2vec_inference.add_argument(
        "--model",
        type=str,
        required=True,
        help="Either brain2vec_base, brain2vec_large or brain2vec_huge",
    )

    brain2vec_inference.add_argument(
        "--model_weights",
        type=str,
        required=False,
        default="",
        help="Path to brain2vec model weights",
    )

    brain2vec_inference.add_argument(
        "--in_dir",
        type=str,
        required=True,
        help="Input directory with niftii images to perform inference on",
    )

    brain2vec_inference.add_argument(
        "--out_json",
        type=str,
        required=True,
        help="Name of output json file that output embeddings will be saved",
    )

    brain2vec_inference.add_argument(
        "--device",
        type=str,
        default="cuda",
        required=False,
        help="Either cuda, cpu or mps. Note that mps do not support some ops",
    )
    brain2vec_inference.set_defaults(func=run_brain2vec_inference)

    vit_inference = subparsers.add_parser(
        "vit_inference", help="Select downstream vit inference"
    )

    vit_inference.add_argument(
        "--model",
        type=str,
        required=True,
        help="Either vit_base, vit_large or vit_huge",
    )

    vit_inference.add_argument(
        "--img_size",
        type=int,
        required=True,
        help="Image input size. We usually resize to (128, 128, 128) so --img_size=128",
    )

    vit_inference.add_argument(
        "--mode",
        type=str,
        required=True,
        help="Either regression, binary or multiclass",
    )

    vit_inference.add_argument(
        "--num_classes",
        type=int,
        required=False,
        default=1,
        help="Specify the number of classes for multiclass problems. Default = 1",
    )

    vit_inference.add_argument(
        "--model_weights",
        type=str,
        required=False,
        default="",
        help="Path to brain2vec model weights",
    )

    vit_inference.add_argument(
        "--in_dir",
        type=str,
        required=True,
        help="Input directory with niftii images to perform inference on",
    )

    vit_inference.add_argument(
        "--out_csv",
        type=str,
        required=True,
        help="Name of output csv file with predictions",
    )

    vit_inference.add_argument(
        "--out_json",
        type=str,
        default="",
        required=False,
        help="If provided, output features will be saved in this json file",
    )

    vit_inference.add_argument(
        "--device",
        type=str,
        default="cuda",
        required=False,
        help="Either cuda, cpu or mps. Note that mps do not support some ops",
    )
    vit_inference.set_defaults(func=run_vit_inference)

    brain2vec_attentive_probing = subparsers.add_parser(
        "attentive_probing", help="Select inference with attentive probing"
    )

    brain2vec_attentive_probing.add_argument(
        "--model",
        type=str,
        required=True,
        help="Either vit_base, vit_large or vit_huge",
    )

    brain2vec_attentive_probing.add_argument(
        "--img_size",
        type=int,
        required=True,
        help="Image input size. We usually resize to (128, 128, 128) so --img_size=128",
    )

    brain2vec_attentive_probing.add_argument(
        "--model_weights",
        type=str,
        required=False,
        default="",
        help="Path to brain2vec model weights",
    )

    brain2vec_attentive_probing.add_argument(
        "--in_dir",
        type=str,
        required=True,
        help="Input directory with niftii images to perform inference on",
    )

    brain2vec_attentive_probing.add_argument(
        "--probing_type",
        type=str,
        required=False,
        default="classic",
        help="Probing type. Either classic or ep to follow: https://arxiv.org/pdf/2506.10178",
    )

    brain2vec_attentive_probing.add_argument(
        "--num_queries",
        type=int,
        required=False,
        default=16,
        help="Number of learnable queries. Only for probing_type=ep",
    )

    brain2vec_attentive_probing.add_argument(
        "--label_dict",
        type=str,
        required=True,
        help="A CSV file that includes MRID and target columns (you pass the target as an argument)",
    )

    brain2vec_attentive_probing.add_argument(
        "--target",
        type=str,
        required=True,
        help="The name of the target column in label_dict",
    )

    brain2vec_attentive_probing.add_argument(
        "--num_classes",
        type=int,
        required=False,
        default=1,
        help="Specify the number of classes for multiclass problems. Default = 1",
    )

    brain2vec_attentive_probing.add_argument(
        "--mode",
        type=str,
        required=True,
        help="Either regression, binary or multiclass",
    )

    brain2vec_attentive_probing.add_argument(
        "--depth",
        type=int,
        required=False,
        default=1,
        help="The depth (n.o. transformer blocks) of the AttentiveClassifier",
    )

    brain2vec_attentive_probing.add_argument(
        "--num_heads",
        type=int,
        required=False,
        default=8,
        help="Number of heads for the AttentiveClassifier",
    )

    brain2vec_attentive_probing.add_argument(
        "--attn_drop",
        type=float,
        required=False,
        default=0.0,
        help="Attention dropout to be applied.",
    )

    brain2vec_attentive_probing.add_argument(
        "--proj_drop",
        type=float,
        required=False,
        default=0.0,
        help="Projection dropout to be applied.",
    )

    brain2vec_attentive_probing.add_argument(
        "--batch_size",
        type=int,
        required=False,
        default=8,
        help="Training batch size for the AttentiveClassifier. Value depends on dataset's size",
    )

    brain2vec_attentive_probing.add_argument(
        "--lr",
        type=float,
        required=False,
        default=0.01,
        help="Initial learning rate for attentive probing",
    )

    brain2vec_attentive_probing.add_argument(
        "--weight_decay",
        type=float,
        required=False,
        default=0.05,
        help="L2 regularization for attentive probing",
    )

    brain2vec_attentive_probing.add_argument(
        "--epochs",
        type=int,
        required=False,
        default=20,
        help="Total number of epochs that the AttentiveClassifier will be trained for",
    )

    brain2vec_attentive_probing.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffles the MRIDs before splitting into sets",
    )

    brain2vec_attentive_probing.add_argument(
        "--stratify",
        action="store_true",
        help="If mode=binary/multiclass use the labels to stratify data into train/test",
    )

    brain2vec_attentive_probing.add_argument(
        "--device",
        type=str,
        default="cuda",
        required=False,
        help="Either cuda, cpu or mps. Note that mps do not support some ops",
    )
    brain2vec_attentive_probing.set_defaults(func=run_brain2vec_attentive_probing)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
