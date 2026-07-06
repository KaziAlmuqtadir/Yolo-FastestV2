import argparse
import os

import torch
from torchsummary import summary

import model.detector
import utils.datasets
import utils.utils

if __name__ == "__main__":
    # Specify the training configuration file
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", type=str, default="", help="Specify training profile *.data"
    )
    parser.add_argument("--weights", type=str, default="", help="The path of the model")
    opt = parser.parse_args()
    cfg = utils.utils.load_datafile(opt.data)

    assert os.path.exists(opt.weights), "Please provide a valid model path"

    # Print configuration details
    print("Evaluation configuration:")
    print("model_name:%s" % cfg["model_name"])
    print("width:%d height:%d" % (cfg["width"], cfg["height"]))
    print("val:%s" % (cfg["val"]))
    print("model_path:%s" % (opt.weights))

    # Load the validation data
    val_dataset = utils.datasets.TensorDataset(
        cfg["val"], cfg["width"], cfg["height"], imgaug=False
    )

    batch_size = int(cfg["batch_size"] / cfg["subdivisions"])
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])

    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=utils.datasets.collate_fn,
        num_workers=nw,
        pin_memory=True,
        drop_last=False,
        persistent_workers=True,
    )

    # Select the backend device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Initialize the model
    model = model.detector.Detector(cfg["classes"], cfg["anchor_num"], True).to(device)
    model.load_state_dict(torch.load(opt.weights, map_location=device))
    # sets the module in eval node
    model.eval()

    # Print the model summary
    summary(model, input_size=(3, cfg["height"], cfg["width"]))

    # Evaluate the model
    print("Computing mAP...")
    _, _, AP, _ = utils.utils.evaluation(val_dataloader, cfg, model, device)
    print("Computing precision and recall...")
    precision, recall, _, f1 = utils.utils.evaluation(
        val_dataloader, cfg, model, device, 0.3
    )
    print("Precision:%f Recall:%f AP:%f F1:%f" % (precision, recall, AP, f1))
