import torch
import torchvision
from image_utils import imshow_normalized


def save_model(path, model):
    torch.save(model.state_dict(), path)


def load_model(path, model):
    model.load_state_dict(torch.load(path, weights_only=True))


def sample_dataset(data_loader, batch_size, classes):
    dataiter = iter(data_loader)
    images, labels = next(dataiter)

    print(' '.join(f'{classes[labels[j]]:5s}' for j in range(batch_size)))
    imshow_normalized(torchvision.utils.make_grid(images))
