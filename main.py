import torch
import torch.nn as nn
import torch.optim as optim
from models.imageclassifier import ImageClassifier
from datasets.cifar10 import Cifar10
from dataset_utils import sample_dataset
from evaluation import evaluate_accuracy


def main():
    batch_size = 4
    num_of_epochs = 10
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    cifar10 = Cifar10(batch_size=batch_size)
    
    sample_dataset(cifar10.testloader, batch_size, cifar10.classes)

    model = ImageClassifier()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    for epoch in range(num_of_epochs):
        running_loss = 0.0
        for i, data in enumerate(cifar10.trainloader, 0):
            inputs, labels = data
            optimizer.zero_grad()
 
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if i % 2000 == 1999:
                print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 2000:.3f}')
                running_loss = 0.0

    evaluate_accuracy(model, cifar10.testloader)


if __name__ == "__main__":
    main()
