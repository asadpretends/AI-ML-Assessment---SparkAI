import torch
import torch.nn as nn
import torch.optim as optim
import time
import copy
from .config import Config

def train_model(model, dataloaders, dataset_sizes, criterion, optimizer, scheduler, num_epochs=25):
    since = time.time()

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(Config.DEVICE)
                labels = labels.to(Config.DEVICE)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:4f}')

    model.load_state_dict(best_model_wts)
    return model

if __name__ == "__main__":
    import argparse
    from .data import get_dataloaders
    from .model import get_model
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='resnet', choices=['simple', 'resnet'])
    parser.add_argument('--epochs', type=int, default=Config.EPOCHS)
    args = parser.parse_args()
    
    print(f"Training {args.model} model...")
    
    dataloaders, dataset_sizes, class_names = get_dataloaders()
    model = get_model(args.model, num_classes=len(class_names))
    model = model.to(Config.DEVICE)
    
    criterion = nn.CrossEntropyLoss()
    
    # Observe that all parameters are being optimized for simple model, 
    # but only last layer for resnet (feature extraction)
    if args.model == 'resnet':
        params_to_update = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                params_to_update.append(param)
        optimizer = optim.SGD(params_to_update, lr=0.001, momentum=0.9)
    else:
        optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
        
    exp_lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    model = train_model(model, dataloaders, dataset_sizes, criterion, optimizer, exp_lr_scheduler, num_epochs=args.epochs)
    
    torch.save(model.state_dict(), f"{args.model}_{Config.MODEL_SAVE_PATH}")
    print(f"Model saved to {args.model}_{Config.MODEL_SAVE_PATH}")
