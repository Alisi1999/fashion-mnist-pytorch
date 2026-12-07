"""Write the held-out six-class confusion matrix for a local checkpoint."""
import argparse
import csv
import sys

import torch
from torch.utils.data import DataLoader

from fmnist import FMNIST
from project_main import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_type", choices=["CNN", "MLP"])
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    model = load_model(args.checkpoint, args.model_type, .001).cpu().eval()
    counts = torch.zeros((6, 6), dtype=torch.long)
    with torch.inference_mode():
        for images, labels in DataLoader(FMNIST(train=False), batch_size=256):
            predictions = model(images).argmax(dim=1)
            counts += torch.bincount(labels * 6 + predictions, minlength=36).reshape(6, 6)
    writer = csv.writer(sys.stdout)
    writer.writerow(["actual/predicted", *FMNIST.selected_classes])
    for label, row in zip(FMNIST.selected_classes, counts.tolist()):
        writer.writerow([label, *row])


if __name__ == "__main__":
    main()
