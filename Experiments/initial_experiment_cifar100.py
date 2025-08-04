import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
from torch.utils.data import DataLoader, Subset
import math

class BasicBlock(nn.Module):
    """Basic residual block for Wide ResNet"""
    def __init__(self, in_planes, out_planes, stride, dropout_rate=0.0):
        super(BasicBlock, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.dropout_rate = dropout_rate
        self.equalInOut = (in_planes == out_planes)
        self.convShortcut = (not self.equalInOut) and nn.Conv2d(in_planes, out_planes,
                                                                 kernel_size=1, stride=stride,
                                                                 padding=0, bias=False) or None

    def forward(self, x):
        if not self.equalInOut:
            x = self.relu1(self.bn1(x))
        else:
            out = self.relu1(self.bn1(x))
        out = self.relu2(self.bn2(self.conv1(out if self.equalInOut else x)))
        if self.dropout_rate > 0:
            out = F.dropout(out, p=self.dropout_rate, training=self.training)
        out = self.conv2(out)
        return torch.add(x if self.equalInOut else self.convShortcut(x), out)

class NetworkBlock(nn.Module):
    """Network block consisting of multiple BasicBlocks"""
    def __init__(self, nb_layers, in_planes, out_planes, block, stride, dropout_rate=0.0):
        super(NetworkBlock, self).__init__()
        self.layer = self._make_layer(block, in_planes, out_planes, nb_layers, stride, dropout_rate)

    def _make_layer(self, block, in_planes, out_planes, nb_layers, stride, dropout_rate):
        layers = []
        for i in range(int(nb_layers)):
            layers.append(block(i == 0 and in_planes or out_planes, out_planes,
                                i == 0 and stride or 1, dropout_rate))
        return nn.Sequential(*layers)

    def forward(self, x):
        return self.layer(x)

class WideResNetColumn(nn.Module):
    """Wide ResNet-28-10 column for CIFAR-100"""
    def __init__(self, num_classes=20, depth=28, widen_factor=10, dropout_rate=0.3):
        super(WideResNetColumn, self).__init__()
        nChannels = [16, 16*widen_factor, 32*widen_factor, 64*widen_factor]
        assert((depth - 4) % 6 == 0)
        n = (depth - 4) / 6
        block = BasicBlock
        
        # Initial convolution
        self.conv1 = nn.Conv2d(3, nChannels[0], kernel_size=3, stride=1,
                               padding=1, bias=False)
        
        # Residual blocks
        self.block1 = NetworkBlock(n, nChannels[0], nChannels[1], block, 1, dropout_rate)
        self.block2 = NetworkBlock(n, nChannels[1], nChannels[2], block, 2, dropout_rate)
        self.block3 = NetworkBlock(n, nChannels[2], nChannels[3], block, 2, dropout_rate)
        
        # Final layers
        self.bn1 = nn.BatchNorm2d(nChannels[3])
        self.relu = nn.ReLU(inplace=True)
        self.fc = nn.Linear(nChannels[3], num_classes)
        self.nChannels = nChannels[3]

        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        out = self.conv1(x)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.relu(self.bn1(out))
        out = F.avg_pool2d(out, 8)
        out = out.view(-1, self.nChannels)
        return self.fc(out)

class ProgressiveNN(nn.Module):
    """Progressive NN with 5 CNN columns for CIFAR-100 (20 superclasses split into 5 tasks)"""
    def __init__(self, num_columns=5, classes_per_column=20):
        super().__init__()
        self.num_columns = num_columns
        self.classes_per_column = classes_per_column
        
        # Create 5 columns, each handling 20 classes (4 superclasses each)
        self.columns = nn.ModuleList([
            WideResNetColumn(num_classes=classes_per_column) 
            for _ in range(num_columns)
        ])
        
    def forward_column(self, x, column_id):
        return self.columns[column_id](x)
    
    def forward_all_columns(self, x):
        """Forward through all columns and return list of outputs"""
        return [column(x) for column in self.columns]

def create_task_datasets():
    """Split CIFAR-100 into 5 tasks of 20 classes each (4 superclasses per task)"""
    
    # CIFAR-100 superclass mapping (20 superclasses, 5 classes each)
    # We'll group superclasses into 5 tasks of 4 superclasses each
    superclass_to_classes = {
        0: [4, 30, 55, 72, 95],     # aquatic mammals
        1: [1, 32, 67, 73, 91],     # fish  
        2: [54, 62, 70, 82, 92],    # flowers
        3: [9, 10, 16, 28, 61],     # food containers
        4: [0, 51, 53, 57, 83],     # fruit and vegetables
        5: [22, 39, 40, 86, 87],    # household electrical devices
        6: [5, 20, 25, 84, 94],     # household furniture
        7: [6, 7, 14, 18, 24],      # insects
        8: [3, 42, 43, 88, 97],     # large carnivores
        9: [12, 17, 37, 68, 76],    # large man-made outdoor things
        10: [23, 33, 49, 60, 71],   # large natural outdoor scenes
        11: [15, 19, 21, 31, 38],   # large omnivores and herbivores
        12: [34, 63, 64, 66, 75],   # medium-sized mammals
        13: [26, 45, 77, 79, 99],   # non-insect invertebrates
        14: [2, 11, 35, 46, 98],    # people
        15: [27, 29, 44, 78, 93],   # reptiles
        16: [36, 50, 65, 74, 80],   # small mammals
        17: [47, 52, 56, 59, 96],   # trees
        18: [8, 13, 48, 58, 90],    # vehicles 1
        19: [41, 69, 81, 85, 89]    # vehicles 2
    }
    
    # Group superclasses into 5 tasks (4 superclasses each)
    task_superclasses = [
        [0, 1, 2, 3],      # Task 0: aquatic mammals, fish, flowers, food containers
        [4, 5, 6, 7],      # Task 1: fruit/veg, household electrical, household furniture, insects
        [8, 9, 10, 11],    # Task 2: large carnivores, large man-made, large natural, large omnivores  
        [12, 13, 14, 15],  # Task 3: medium mammals, non-insect invertebrates, people, reptiles
        [16, 17, 18, 19]   # Task 4: small mammals, trees, vehicles 1, vehicles 2
    ]
    
    # Convert to class indices for each task
    task_classes = []
    for task_superclasses_list in task_superclasses:
        task_class_list = []
        for superclass in task_superclasses_list:
            task_class_list.extend(superclass_to_classes[superclass])
        task_classes.append(sorted(task_class_list))
    
    # Enhanced data augmentation for training
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomCrop(32, padding=4),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))  # CIFAR-100 statistics
    ])
    
    # Test transform without augmentation
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))  # CIFAR-100 statistics
    ])
    
    # Load full CIFAR-100 dataset
    train_dataset = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=train_transform)
    test_dataset = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=test_transform)
    
    # Split into task datasets
    task_train_datasets = []
    task_test_datasets = []
    
    for task_id, classes in enumerate(task_classes):
        # Get indices for this task's classes
        train_indices = [i for i, (_, label) in enumerate(train_dataset) if label in classes]
        test_indices = [i for i, (_, label) in enumerate(test_dataset) if label in classes]
        
        # Create subsets
        task_train = Subset(train_dataset, train_indices)
        task_test = Subset(test_dataset, test_indices)
        
        task_train_datasets.append(task_train)
        task_test_datasets.append(task_test)
        
        print(f"Task {task_id}: {len(classes)} classes, {len(train_indices)} train samples, {len(test_indices)} test samples")
        print(f"  Classes: {classes}")
    
    return task_train_datasets, task_test_datasets, task_classes

def relabel_for_task(dataset, task_id, task_classes):
    """Relabel dataset for task: map original CIFAR-100 labels to 0-19 for each task"""
    new_dataset = []
    class_mapping = {orig_class: new_idx for new_idx, orig_class in enumerate(task_classes[task_id])}
    
    for data, label in dataset:
        if label in class_mapping:
            new_label = class_mapping[label]
            new_dataset.append((data, new_label))
    return new_dataset

def train_column(model, task_dataset, column_id, task_classes, epochs=40, device='cpu'):
    """Train a specific column on a task with validation tracking"""
    print(f"Training column {column_id} on {device}...")
    
    # Relabel dataset for this task
    relabeled_data = relabel_for_task(task_dataset, column_id, task_classes)
    
    # Split into train/val (80/20 split)
    dataset_size = len(relabeled_data)
    train_size = int(0.8 * dataset_size)
    val_size = dataset_size - train_size
    
    train_data = relabeled_data[:train_size]
    val_data = relabeled_data[train_size:]
    
    # Create dataloaders (larger batch size for Wide ResNet)
    train_dataloader = DataLoader(train_data, batch_size=128, shuffle=True)
    val_dataloader = DataLoader(val_data, batch_size=128, shuffle=False)
    
    # Wide ResNet training parameters (SGD is typically better than Adam for ResNets)
    optimizer = optim.SGD(model.columns[column_id].parameters(), lr=0.01, 
                         momentum=0.9, weight_decay=5e-4, nesterov=True)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[15, 25, 35], gamma=0.2)
    criterion = nn.CrossEntropyLoss()
    
    print(f"  Training samples: {train_size}, Validation samples: {val_size}")
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, targets) in enumerate(train_dataloader):
            # Move data to device
            data, targets = data.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model.forward_column(data, column_id)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += targets.size(0)
            train_correct += predicted.eq(targets).sum().item()
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, targets in val_dataloader:
                data, targets = data.to(device), targets.to(device)
                outputs = model.forward_column(data, column_id)
                loss = criterion(outputs, targets)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()
        
        # Calculate metrics
        train_loss_avg = train_loss / len(train_dataloader)
        val_loss_avg = val_loss / len(val_dataloader)
        train_acc = 100. * train_correct / train_total
        val_acc = 100. * val_correct / val_total
        
        # Print progress every 5 epochs or on the last epoch
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch+1:2d}/{epochs}: Train Loss: {train_loss_avg:.4f}, Train Acc: {train_acc:5.2f}% | Val Loss: {val_loss_avg:.4f}, Val Acc: {val_acc:5.2f}%")
        
        # Step the scheduler
        scheduler.step()

def compute_entropy(probs):
    """Compute normalized entropy of probability distribution"""
    # Add small epsilon to avoid log(0)
    eps = 1e-10
    probs = probs + eps
    entropy = -torch.sum(probs * torch.log(probs), dim=1)
    # Normalize by log(num_classes) - here we have 20 classes per column
    normalized_entropy = entropy / math.log(20)
    return normalized_entropy

def evaluate_model(model, test_datasets, task_classes, device='cpu'):
    """Evaluate model with different column selection strategies"""
    model.eval()
    
    # Combine test datasets for mixed evaluation
    all_test_data = []
    true_tasks = []
    
    # Add data from all tasks
    for task_id, task_dataset in enumerate(test_datasets):
        task_relabeled = relabel_for_task(task_dataset, task_id, task_classes)
        for data, label in task_relabeled:
            all_test_data.append((data, label))
            true_tasks.append(task_id)  # True task ID
    
    # Shuffle the combined data
    combined = list(zip(all_test_data, true_tasks))
    np.random.shuffle(combined)
    all_test_data, true_tasks = zip(*combined)
    
    dataloader = DataLoader(all_test_data, batch_size=128, shuffle=False)
    
    # Track results for each method: [class_correct, column_correct]
    results = {
        'top1_softmax': [0, 0],
        'random_column': [0, 0], 
        'lowest_entropy': [0, 0],
        'entropy_weighted_linear': [0, 0],
        'entropy_weighted_exp': [0, 0],
        'oracle': [0, 0]
    }
    total_samples = 0
    
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(dataloader):
            # Move data to device
            data, targets = data.to(device), targets.to(device)
            
            batch_size = data.size(0)
            batch_true_tasks = true_tasks[batch_idx*128:(batch_idx+1)*128]
            
            # Get outputs from all columns
            all_outputs = model.forward_all_columns(data)
            
            # Convert to probabilities
            probs = [torch.softmax(output, dim=1) for output in all_outputs]
            
            # Compute entropies
            entropies = [compute_entropy(prob) for prob in probs]
            
            for i in range(batch_size):
                if total_samples >= len(true_tasks):
                    break
                    
                true_task = batch_true_tasks[i]
                true_label = targets[i].item()
                
                # Method 1: Top-1 Softmax (highest probability across all columns)
                max_probs = [torch.max(probs[j][i]).item() for j in range(model.num_columns)]
                top1_column = max_probs.index(max(max_probs))
                top1_class = torch.argmax(probs[top1_column][i]).item()
                if top1_class == true_label:
                    results['top1_softmax'][0] += 1
                if top1_column == true_task:
                    results['top1_softmax'][1] += 1
                
                # Method 2: Random column selection
                random_column = np.random.choice(model.num_columns)
                random_pred = torch.argmax(probs[random_column][i]).item()
                if random_pred == true_label:
                    results['random_column'][0] += 1
                if random_column == true_task:
                    results['random_column'][1] += 1
                
                # Method 3: Lowest entropy column selection
                min_entropy_idx = min(range(model.num_columns), key=lambda j: entropies[j][i])
                entropy_pred = torch.argmax(probs[min_entropy_idx][i]).item()
                if entropy_pred == true_label:
                    results['lowest_entropy'][0] += 1
                if min_entropy_idx == true_task:
                    results['lowest_entropy'][1] += 1
                
                # Method 4: Entropy-weighted marginalization (linear)
                inv_entropies = [1.0 / (entropies[j][i].item() + 1e-10) for j in range(model.num_columns)]
                total_inv = sum(inv_entropies)
                weights_linear = [inv_entropies[j] / total_inv for j in range(model.num_columns)]
                
                # Compute weighted probabilities for each class
                weighted_probs_linear = torch.zeros(20, device=device)
                for j in range(model.num_columns):
                    weighted_probs_linear += probs[j][i] * weights_linear[j]
                
                linear_pred = torch.argmax(weighted_probs_linear).item()
                linear_column = weights_linear.index(max(weights_linear))
                if linear_pred == true_label:
                    results['entropy_weighted_linear'][0] += 1
                if linear_column == true_task:
                    results['entropy_weighted_linear'][1] += 1
                
                # Method 5: Entropy-weighted marginalization (exponential)
                # Cap the inverse entropy to prevent overflow
                inv_entropies_exp = [min(1.0 / (entropies[j][i].item() + 1e-10), 50.0) for j in range(model.num_columns)]
                exp_inv_entropies = [math.exp(inv_ent) for inv_ent in inv_entropies_exp]
                total_exp = sum(exp_inv_entropies)
                weights_exp = [exp_inv_entropies[j] / total_exp for j in range(model.num_columns)]
                
                # Compute weighted probabilities for each class
                weighted_probs_exp = torch.zeros(20, device=device)
                for j in range(model.num_columns):
                    weighted_probs_exp += probs[j][i] * weights_exp[j]
                
                exp_pred = torch.argmax(weighted_probs_exp).item()
                exp_column = weights_exp.index(max(weights_exp))
                if exp_pred == true_label:
                    results['entropy_weighted_exp'][0] += 1
                if exp_column == true_task:
                    results['entropy_weighted_exp'][1] += 1
                
                # Method 6: Oracle (true task) selection
                oracle_pred = torch.argmax(probs[true_task][i]).item()
                if oracle_pred == true_label:
                    results['oracle'][0] += 1
                results['oracle'][1] += 1  # Oracle always selects correct column
                
                total_samples += 1
    
    # Print results
    print(f"Results on {total_samples} test samples:")
    print("=" * 60)
    print(f"{'Method':<25} {'Class Acc':<12} {'Column Acc':<12}")
    print("-" * 60)
    
    method_names = {
        'top1_softmax': 'Top-1 Softmax',
        'random_column': 'Random Column', 
        'lowest_entropy': 'Lowest Entropy',
        'entropy_weighted_linear': 'Entropy Weighted (Linear)',
        'entropy_weighted_exp': 'Entropy Weighted (Exp)',
        'oracle': 'Oracle (Upper Bound)'
    }
    
    for method, name in method_names.items():
        class_acc = results[method][0] / total_samples
        col_acc = results[method][1] / total_samples
        print(f"{name:<25} {class_acc:<12.3f} {col_acc:<12.3f}")

def main():
    print("Starting CIFAR-100 Progressive NN Experiment")
    print("===========================================")
    
    # Set device (Apple MPS if available, otherwise CPU)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"Using Apple MPS GPU acceleration")
    else:
        device = torch.device("cpu")
        print(f"Using CPU (MPS not available)")
    
    # Create datasets
    task_train_datasets, task_test_datasets, task_classes = create_task_datasets()
    
    # Initialize model and move to device
    model = ProgressiveNN(num_columns=5, classes_per_column=20).to(device)
    
    # Train each column on its respective task
    for i in range(5):
        print(f"\n{'='*50}")
        print(f"Training Column {i} (Task {i})")
        print(f"{'='*50}")
        train_column(model, task_train_datasets[i], column_id=i, task_classes=task_classes, epochs=40, device=device)
    
    # Evaluate
    print("Evaluating model...")
    evaluate_model(model, task_test_datasets, task_classes, device=device)

if __name__ == "__main__":
    main()
