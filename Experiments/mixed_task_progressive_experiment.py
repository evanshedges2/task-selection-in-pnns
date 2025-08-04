import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
from torch.utils.data import DataLoader, Subset
import math
import random

class AdaptiveCNNColumn(nn.Module):
    """Adaptive CNN column for different input types with lateral connections"""
    def __init__(self, input_channels=3, num_classes=10, lateral_size=128):
        super().__init__()
        self.input_channels = input_channels
        self.lateral_size = lateral_size
        self.num_classes = num_classes
        
        # Feature extraction layers - adaptive to handle different complexities
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 32x32 -> 16x16
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 16x16 -> 8x8
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 8x8 -> 4x4
            
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2))  # Adaptive pooling to 2x2
        )
        
        # Lateral connection processing
        self.lateral_projection = nn.Linear(512 * 2 * 2, lateral_size)
        
        # Final classifier (includes space for lateral connections)
        self.classifier = nn.Sequential(
            nn.Linear(512 * 2 * 2 + lateral_size, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x, lateral_input=None):
        # Extract features
        features = self.conv_layers(x)
        features_flat = features.view(features.size(0), -1)
        
        # Generate lateral output for next columns
        lateral_output = self.lateral_projection(features_flat)
        
        # Combine with lateral input if provided
        if lateral_input is not None:
            combined_features = torch.cat([features_flat, lateral_input], dim=1)
        else:
            # Use zeros for lateral input if none provided
            batch_size = features_flat.size(0)
            zero_lateral = torch.zeros(batch_size, self.lateral_size, device=features_flat.device)
            combined_features = torch.cat([features_flat, zero_lateral], dim=1)
        
        # Final classification
        logits = self.classifier(combined_features)
        
        return logits, lateral_output

class MixedTaskProgressiveNN(nn.Module):
    """Progressive NN with variable number of classes per column"""
    def __init__(self, task_definitions):
        super().__init__()
        self.num_columns = len(task_definitions)
        self.task_definitions = task_definitions
        
        # Create columns with appropriate number of classes
        self.columns = nn.ModuleList([
            AdaptiveCNNColumn(
                input_channels=3,  # All inputs converted to 3-channel
                num_classes=len(task_def['classes']),
                lateral_size=128
            ) 
            for task_def in task_definitions
        ])
        
    def forward_column(self, x, column_id, lateral_inputs=None):
        """Forward through a specific column with lateral connections"""
        if lateral_inputs is None or column_id == 0:
            return self.columns[column_id](x)
        else:
            # Combine lateral outputs from all previous columns
            combined_lateral = torch.stack(lateral_inputs[:column_id], dim=0).mean(dim=0)
            return self.columns[column_id](x, combined_lateral)
    
    def forward_all_columns(self, x):
        """Forward through all columns and return list of outputs"""
        outputs = []
        lateral_outputs = []
        
        for i in range(self.num_columns):
            if i == 0:
                # First column
                out, lateral = self.columns[i](x)
            else:
                # Use lateral connections from previous columns
                combined_lateral = torch.stack(lateral_outputs, dim=0).mean(dim=0)
                out, lateral = self.columns[i](x, combined_lateral)
            
            outputs.append(out)
            lateral_outputs.append(lateral)
        
        return outputs

def create_task_definitions():
    """Create reproducible task definitions mixing datasets and varying class counts"""
    # Set seed for reproducible task generation
    random.seed(42)
    np.random.seed(42)
    
    # Define all available classes
    mnist_classes = [(i, 'mnist') for i in range(10)]
    cifar10_classes = [(i, 'cifar10') for i in range(10)]
    cifar100_classes = [(i, 'cifar100') for i in range(100)]
    
    all_classes = mnist_classes + cifar10_classes + cifar100_classes
    random.shuffle(all_classes)  # Randomize order
    
    task_definitions = []
    current_idx = 0
    
    # Create varying task sizes (2-15 classes per task)
    task_sizes = []
    while current_idx < len(all_classes):
        remaining = len(all_classes) - current_idx
        if remaining <= 15:
            task_sizes.append(remaining)
            break
        else:
            # Random task size between 2 and min(15, remaining)
            size = random.randint(2, min(15, remaining))
            task_sizes.append(size)
            current_idx += size
    
    print(f"Generated {len(task_sizes)} tasks with sizes: {task_sizes[:20]}...")  # Show first 20
    
    # Create task definitions
    current_idx = 0
    for task_id, task_size in enumerate(task_sizes):
        task_classes = all_classes[current_idx:current_idx + task_size]
        
        # Group by dataset for easier processing
        mnist_classes_in_task = [cls[0] for cls in task_classes if cls[1] == 'mnist']
        cifar10_classes_in_task = [cls[0] for cls in task_classes if cls[1] == 'cifar10']
        cifar100_classes_in_task = [cls[0] for cls in task_classes if cls[1] == 'cifar100']
        
        task_def = {
            'task_id': task_id,
            'classes': task_classes,
            'mnist_classes': mnist_classes_in_task,
            'cifar10_classes': cifar10_classes_in_task,
            'cifar100_classes': cifar100_classes_in_task,
            'num_classes': len(task_classes)
        }
        
        task_definitions.append(task_def)
        current_idx += task_size
    
    return task_definitions

def create_mixed_task_datasets(task_definitions):
    """Create datasets for mixed tasks"""
    
    # Common size for all images
    image_size = 32
    
    # Transforms for different datasets (normalize to 3-channel)
    mnist_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),  # Convert to 3-channel
        transforms.Normalize((0.1307, 0.1307, 0.1307), (0.3081, 0.3081, 0.3081))
    ])
    
    fashion_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(), 
        transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),  # Convert to 3-channel
        transforms.Normalize((0.2860, 0.2860, 0.2860), (0.3530, 0.3530, 0.3530))
    ])
    
    cifar10_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    cifar100_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    # Load base datasets
    print("Loading base datasets...")
    mnist_train = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=mnist_transform)
    mnist_test = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=mnist_transform)
    
    # Use FashionMNIST for MNIST classes 0-4, regular MNIST for 5-9 to add variety
    fashion_train = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True, transform=fashion_transform)
    fashion_test = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=fashion_transform)
    
    cifar10_train = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=cifar10_transform)
    cifar10_test = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=cifar10_transform)
    
    cifar100_train = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=cifar100_transform)
    cifar100_test = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=cifar100_transform)
    
    # Create task-specific datasets
    train_datasets = []
    test_datasets = []
    
    for task_def in task_definitions:
        # Create combined dataset for this task
        class MixedTaskDataset:
            def __init__(self, task_def, base_datasets, is_train=True):
                self.task_def = task_def
                self.is_train = is_train
                self.data_items = []
                
                # Process each dataset type
                if task_def['mnist_classes']:
                    # Use Fashion-MNIST for classes 0-4, regular MNIST for 5-9
                    for local_class_idx, orig_class in enumerate(task_def['mnist_classes']):
                        if orig_class < 5:
                            dataset = base_datasets['fashion_train'] if is_train else base_datasets['fashion_test']
                        else:
                            dataset = base_datasets['mnist_train'] if is_train else base_datasets['mnist_test']
                            orig_class -= 5  # Adjust class index for regular MNIST
                        
                        # Find samples with this original class
                        for i, (img, label) in enumerate(dataset):
                            if label == orig_class:
                                self.data_items.append((img, local_class_idx))
                
                if task_def['cifar10_classes']:
                    cifar10_offset = len(task_def['mnist_classes'])
                    dataset = base_datasets['cifar10_train'] if is_train else base_datasets['cifar10_test']
                    
                    for local_class_idx, orig_class in enumerate(task_def['cifar10_classes']):
                        for i, (img, label) in enumerate(dataset):
                            if label == orig_class:
                                self.data_items.append((img, local_class_idx + cifar10_offset))
                
                if task_def['cifar100_classes']:
                    cifar100_offset = len(task_def['mnist_classes']) + len(task_def['cifar10_classes'])
                    dataset = base_datasets['cifar100_train'] if is_train else base_datasets['cifar100_test']
                    
                    for local_class_idx, orig_class in enumerate(task_def['cifar100_classes']):
                        for i, (img, label) in enumerate(dataset):
                            if label == orig_class:
                                self.data_items.append((img, local_class_idx + cifar100_offset))
                
                # Shuffle the combined data
                random.seed(42 + task_def['task_id'])  # Reproducible per task
                random.shuffle(self.data_items)
                
            def __len__(self):
                return len(self.data_items)
                
            def __getitem__(self, idx):
                return self.data_items[idx]
        
        base_datasets_dict = {
            'mnist_train': mnist_train,
            'mnist_test': mnist_test,
            'fashion_train': fashion_train,
            'fashion_test': fashion_test,
            'cifar10_train': cifar10_train,
            'cifar10_test': cifar10_test,
            'cifar100_train': cifar100_train,
            'cifar100_test': cifar100_test
        }
        
        train_dataset = MixedTaskDataset(task_def, base_datasets_dict, is_train=True)
        test_dataset = MixedTaskDataset(task_def, base_datasets_dict, is_train=False)
        
        train_datasets.append(train_dataset)
        test_datasets.append(test_dataset)
        
        # Print task info for first few tasks
        if task_def['task_id'] < 10:
            datasets_involved = []
            if task_def['mnist_classes']: datasets_involved.append(f"MNIST({len(task_def['mnist_classes'])})")
            if task_def['cifar10_classes']: datasets_involved.append(f"CIFAR10({len(task_def['cifar10_classes'])})")
            if task_def['cifar100_classes']: datasets_involved.append(f"CIFAR100({len(task_def['cifar100_classes'])})")
            
            print(f"Task {task_def['task_id']}: {task_def['num_classes']} classes from {', '.join(datasets_involved)}")
            print(f"  Train: {len(train_dataset)} samples, Test: {len(test_dataset)} samples")
    
    return train_datasets, test_datasets

def train_column(model, task_dataset, column_id, epochs=10, device='cpu'):
    """Train a specific column on a task"""
    print(f"Training column {column_id} on {device}...")
    
    # Create dataloader
    dataloader = DataLoader(task_dataset, batch_size=128, shuffle=True)
    
    # Use decreasing learning rate as tasks get more complex
    base_lr = 0.001
    lr = base_lr * (0.95 ** (column_id // 10))  # Decrease every 10 tasks
    
    # Only train the specific column
    optimizer = optim.Adam(model.columns[column_id].parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, targets) in enumerate(dataloader):
            # Move data to device
            data, targets = data.to(device), targets.to(device)
            
            optimizer.zero_grad()
            
            # Forward through column with lateral connections
            if column_id == 0:
                outputs, _ = model.columns[column_id](data)
            else:
                # Get lateral inputs from previous columns
                lateral_inputs = []
                with torch.no_grad():
                    for prev_col in range(column_id):
                        if prev_col == 0:
                            _, lateral = model.columns[prev_col](data)
                        else:
                            combined_prev = torch.stack(lateral_inputs, dim=0).mean(dim=0) if lateral_inputs else None
                            _, lateral = model.columns[prev_col](data, combined_prev)
                        lateral_inputs.append(lateral)
                
                # Forward current column with lateral inputs
                combined_lateral = torch.stack(lateral_inputs, dim=0).mean(dim=0)
                outputs, _ = model.columns[column_id](data, combined_lateral)
            
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
        
        acc = 100. * correct / total
        print(f"  Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}, Acc: {acc:.2f}%")

def compute_entropy(probs):
    """Compute normalized entropy of probability distribution"""
    eps = 1e-10
    probs = probs + eps
    entropy = -torch.sum(probs * torch.log(probs), dim=1)
    # Normalize by log(num_classes) for this specific column
    num_classes = probs.shape[1]
    normalized_entropy = entropy / math.log(num_classes)
    return normalized_entropy

def evaluate_progressive(model, test_datasets, task_definitions, num_columns_to_use, device='cpu'):
    """Evaluate model with specific number of columns"""
    model.eval()
    
    # Only use the first num_columns_to_use test datasets
    datasets_to_use = test_datasets[:num_columns_to_use]
    tasks_to_use = task_definitions[:num_columns_to_use]
    
    # Combine test datasets for mixed evaluation
    all_test_data = []
    true_tasks = []
    
    # Add data from used tasks
    for task_id, task_dataset in enumerate(datasets_to_use):
        for data, label in task_dataset:
            all_test_data.append((data, label))
            true_tasks.append(task_id)
    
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
        'lowest_entropy_normalized': [0, 0],
        'confidence_margin': [0, 0],
        'prediction_variance': [0, 0],
        'entropy_weighted_linear': [0, 0],
        'entropy_weighted_linear_normalized': [0, 0],
        'entropy_weighted_exp': [0, 0],
        'entropy_weighted_exp_normalized': [0, 0],
        'oracle': [0, 0]
    }
    total_samples = 0
    
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(dataloader):
            # Move data to device
            data, targets = data.to(device), targets.to(device)
            
            batch_size = data.size(0)
            batch_true_tasks = true_tasks[batch_idx*128:(batch_idx+1)*128]
            
            # Get outputs from only the first num_columns_to_use columns
            all_outputs = []
            lateral_outputs = []
            
            for i in range(num_columns_to_use):
                if i == 0:
                    out, lateral = model.columns[i](data)
                else:
                    combined_lateral = torch.stack(lateral_outputs, dim=0).mean(dim=0)
                    out, lateral = model.columns[i](data, combined_lateral)
                
                all_outputs.append(out)
                lateral_outputs.append(lateral)
            
            # Convert to probabilities
            probs = [torch.softmax(output, dim=1) for output in all_outputs]
            
            # Compute raw entropies (not normalized)
            raw_entropies = []
            for prob in probs:
                eps = 1e-10
                prob_safe = prob + eps
                entropy = -torch.sum(prob_safe * torch.log(prob_safe), dim=1)
                raw_entropies.append(entropy)
            
            # Compute normalized entropies (divided by log(num_classes))
            normalized_entropies = []
            for j, prob in enumerate(probs):
                eps = 1e-10
                prob_safe = prob + eps
                entropy = -torch.sum(prob_safe * torch.log(prob_safe), dim=1)
                num_classes = tasks_to_use[j]['num_classes']
                normalized_entropy = entropy / math.log(num_classes)
                normalized_entropies.append(normalized_entropy)
            
            # Compute confidence margins (gap between top-2 predictions)
            margins = []
            for prob in probs:
                sorted_probs = torch.sort(prob, dim=1, descending=True)[0]
                margin = sorted_probs[:, 0] - sorted_probs[:, 1]  # top1 - top2
                margins.append(margin)
            
            # Compute prediction variances
            variances = []
            for prob in probs:
                variance = torch.var(prob, dim=1)
                variances.append(variance)
            
            for i in range(batch_size):
                if total_samples >= len(true_tasks):
                    break
                    
                true_task = batch_true_tasks[i]
                true_label = targets[i].item()
                
                # Method 1: Top-1 Softmax
                max_probs = [torch.max(probs[j][i]).item() for j in range(num_columns_to_use)]
                top1_column = max_probs.index(max(max_probs))
                top1_class = torch.argmax(probs[top1_column][i]).item()
                if top1_class == true_label:
                    results['top1_softmax'][0] += 1
                if top1_column == true_task:
                    results['top1_softmax'][1] += 1
                
                # Method 2: Random column selection
                random_column = np.random.choice(num_columns_to_use)
                random_pred = torch.argmax(probs[random_column][i]).item()
                if random_pred == true_label:
                    results['random_column'][0] += 1
                if random_column == true_task:
                    results['random_column'][1] += 1
                
                # Method 3: Lowest raw entropy column selection
                min_raw_entropy_idx = min(range(num_columns_to_use), key=lambda j: raw_entropies[j][i])
                raw_entropy_pred = torch.argmax(probs[min_raw_entropy_idx][i]).item()
                if raw_entropy_pred == true_label:
                    results['lowest_entropy'][0] += 1
                if min_raw_entropy_idx == true_task:
                    results['lowest_entropy'][1] += 1
                
                # Method 4: Lowest normalized entropy column selection
                min_norm_entropy_idx = min(range(num_columns_to_use), key=lambda j: normalized_entropies[j][i])
                norm_entropy_pred = torch.argmax(probs[min_norm_entropy_idx][i]).item()
                if norm_entropy_pred == true_label:
                    results['lowest_entropy_normalized'][0] += 1
                if min_norm_entropy_idx == true_task:
                    results['lowest_entropy_normalized'][1] += 1
                
                # Method 5: Confidence margin (highest margin between top-2 predictions)
                margin_values = [margins[j][i].item() for j in range(num_columns_to_use)]
                max_margin_idx = margin_values.index(max(margin_values))
                margin_pred = torch.argmax(probs[max_margin_idx][i]).item()
                if margin_pred == true_label:
                    results['confidence_margin'][0] += 1
                if max_margin_idx == true_task:
                    results['confidence_margin'][1] += 1
                
                # Method 6: Prediction variance (lowest variance = most confident)
                variance_values = [variances[j][i].item() for j in range(num_columns_to_use)]
                min_variance_idx = variance_values.index(min(variance_values))
                variance_pred = torch.argmax(probs[min_variance_idx][i]).item()
                if variance_pred == true_label:
                    results['prediction_variance'][0] += 1
                if min_variance_idx == true_task:
                    results['prediction_variance'][1] += 1
                
                # Method 7: Entropy-weighted marginalization (linear, raw entropy)
                inv_raw_entropies = [1.0 / (raw_entropies[j][i].item() + 1e-10) for j in range(num_columns_to_use)]
                total_inv_raw = sum(inv_raw_entropies)
                weights_linear_raw = [inv_raw_entropies[j] / total_inv_raw for j in range(num_columns_to_use)]
                
                # For variable classes per column, we need to handle different output sizes
                max_classes = max(tasks_to_use[j]['num_classes'] for j in range(num_columns_to_use))
                weighted_probs_linear_raw = torch.zeros(max_classes, device=device)
                
                for j in range(num_columns_to_use):
                    # Pad probabilities to max_classes if needed
                    prob_j = probs[j][i]
                    if prob_j.shape[0] < max_classes:
                        padded_prob = torch.zeros(max_classes, device=device)
                        padded_prob[:prob_j.shape[0]] = prob_j
                        prob_j = padded_prob
                    
                    weighted_probs_linear_raw += prob_j * weights_linear_raw[j]
                
                linear_raw_pred = torch.argmax(weighted_probs_linear_raw).item()
                linear_raw_column = weights_linear_raw.index(max(weights_linear_raw))
                if linear_raw_pred == true_label:
                    results['entropy_weighted_linear'][0] += 1
                if linear_raw_column == true_task:
                    results['entropy_weighted_linear'][1] += 1
                
                # Method 8: Entropy-weighted marginalization (linear, normalized entropy)
                inv_norm_entropies = [1.0 / (normalized_entropies[j][i].item() + 1e-10) for j in range(num_columns_to_use)]
                total_inv_norm = sum(inv_norm_entropies)
                weights_linear_norm = [inv_norm_entropies[j] / total_inv_norm for j in range(num_columns_to_use)]
                
                weighted_probs_linear_norm = torch.zeros(max_classes, device=device)
                for j in range(num_columns_to_use):
                    prob_j = probs[j][i]
                    if prob_j.shape[0] < max_classes:
                        padded_prob = torch.zeros(max_classes, device=device)
                        padded_prob[:prob_j.shape[0]] = prob_j
                        prob_j = padded_prob
                    
                    weighted_probs_linear_norm += prob_j * weights_linear_norm[j]
                
                linear_norm_pred = torch.argmax(weighted_probs_linear_norm).item()
                linear_norm_column = weights_linear_norm.index(max(weights_linear_norm))
                if linear_norm_pred == true_label:
                    results['entropy_weighted_linear_normalized'][0] += 1
                if linear_norm_column == true_task:
                    results['entropy_weighted_linear_normalized'][1] += 1
                
                # Method 9: Entropy-weighted marginalization (exponential, raw entropy)
                inv_raw_entropies_exp = [min(1.0 / (raw_entropies[j][i].item() + 1e-10), 50.0) for j in range(num_columns_to_use)]
                exp_inv_raw_entropies = [math.exp(inv_ent) for inv_ent in inv_raw_entropies_exp]
                total_exp_raw = sum(exp_inv_raw_entropies)
                weights_exp_raw = [exp_inv_raw_entropies[j] / total_exp_raw for j in range(num_columns_to_use)]
                
                weighted_probs_exp_raw = torch.zeros(max_classes, device=device)
                for j in range(num_columns_to_use):
                    prob_j = probs[j][i]
                    if prob_j.shape[0] < max_classes:
                        padded_prob = torch.zeros(max_classes, device=device)
                        padded_prob[:prob_j.shape[0]] = prob_j
                        prob_j = padded_prob
                    
                    weighted_probs_exp_raw += prob_j * weights_exp_raw[j]
                
                exp_raw_pred = torch.argmax(weighted_probs_exp_raw).item()
                exp_raw_column = weights_exp_raw.index(max(weights_exp_raw))
                if exp_raw_pred == true_label:
                    results['entropy_weighted_exp'][0] += 1
                if exp_raw_column == true_task:
                    results['entropy_weighted_exp'][1] += 1
                
                # Method 10: Entropy-weighted marginalization (exponential, normalized entropy)
                inv_norm_entropies_exp = [min(1.0 / (normalized_entropies[j][i].item() + 1e-10), 50.0) for j in range(num_columns_to_use)]
                exp_inv_norm_entropies = [math.exp(inv_ent) for inv_ent in inv_norm_entropies_exp]
                total_exp_norm = sum(exp_inv_norm_entropies)
                weights_exp_norm = [exp_inv_norm_entropies[j] / total_exp_norm for j in range(num_columns_to_use)]
                
                weighted_probs_exp_norm = torch.zeros(max_classes, device=device)
                for j in range(num_columns_to_use):
                    prob_j = probs[j][i]
                    if prob_j.shape[0] < max_classes:
                        padded_prob = torch.zeros(max_classes, device=device)
                        padded_prob[:prob_j.shape[0]] = prob_j
                        prob_j = padded_prob
                    
                    weighted_probs_exp_norm += prob_j * weights_exp_norm[j]
                
                exp_norm_pred = torch.argmax(weighted_probs_exp_norm).item()
                exp_norm_column = weights_exp_norm.index(max(weights_exp_norm))
                if exp_norm_pred == true_label:
                    results['entropy_weighted_exp_normalized'][0] += 1
                if exp_norm_column == true_task:
                    results['entropy_weighted_exp_normalized'][1] += 1
                
                # Method 11: Oracle (true task) selection
                if true_task < num_columns_to_use:
                    oracle_pred = torch.argmax(probs[true_task][i]).item()
                    if oracle_pred == true_label:
                        results['oracle'][0] += 1
                    results['oracle'][1] += 1
                
                total_samples += 1
    
    return results, total_samples

def main():
    print("Starting Mixed-Task Progressive NN Experiment")
    print("===========================================")
    print("120 mixed tasks with varying class counts from MNIST, CIFAR-10, CIFAR-100")
    print("Features: Lateral connections, confidence margin, prediction variance")
    
    # Set device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"Using Apple MPS GPU acceleration")
    else:
        device = torch.device("cpu")
        print(f"Using CPU (MPS not available)")
    
    # Create task definitions and datasets
    task_definitions = create_task_definitions()
    print(f"\nCreated {len(task_definitions)} tasks")
    
    train_datasets, test_datasets = create_mixed_task_datasets(task_definitions)
    
    # Initialize model and move to device
    model = MixedTaskProgressiveNN(task_definitions).to(device)
    
    # Store progressive results (evaluate every 5 tasks to reduce computation)
    progressive_results = {}
    evaluation_points = list(range(1, 21)) + list(range(25, len(task_definitions)+1, 5))
    
    # Train each column sequentially and evaluate at key points
    for i in range(len(task_definitions)):
        print(f"\n{'='*60}")
        print(f"Training Column {i} (Task {i}) - {task_definitions[i]['num_classes']} classes")
        datasets_info = []
        if task_definitions[i]['mnist_classes']: 
            datasets_info.append(f"MNIST({len(task_definitions[i]['mnist_classes'])})")
        if task_definitions[i]['cifar10_classes']: 
            datasets_info.append(f"CIFAR10({len(task_definitions[i]['cifar10_classes'])})")
        if task_definitions[i]['cifar100_classes']: 
            datasets_info.append(f"CIFAR100({len(task_definitions[i]['cifar100_classes'])})")
        print(f"Datasets: {', '.join(datasets_info)}")
        print(f"{'='*60}")
        
        train_column(model, train_datasets[i], column_id=i, epochs=10, device=device)
        
        # Evaluate at key points
        if (i + 1) in evaluation_points:
            print(f"\n{'='*40}")
            print(f"Evaluating with {i+1} column(s)")
            print(f"{'='*40}")
            
            results, total_samples = evaluate_progressive(model, test_datasets, task_definitions, i+1, device=device)
            progressive_results[i+1] = (results, total_samples)
            
            # Print current results
            print(f"\nResults with {i+1} column(s) on {total_samples} test samples:")
            print("=" * 80)
            print(f"{'Method':<30} {'Class Acc':<12} {'Column Acc':<12}")
            print("-" * 80)
            
            method_names = {
                'top1_softmax': 'Top-1 Softmax',
                'random_column': 'Random Column', 
                'lowest_entropy': 'Lowest Entropy (Raw)',
                'lowest_entropy_normalized': 'Lowest Entropy (Normalized)',
                'confidence_margin': 'Confidence Margin',
                'prediction_variance': 'Prediction Variance',
                'entropy_weighted_linear': 'Entropy Weighted Linear (Raw)',
                'entropy_weighted_linear_normalized': 'Entropy Weighted Linear (Norm)',
                'entropy_weighted_exp': 'Entropy Weighted Exp (Raw)',
                'entropy_weighted_exp_normalized': 'Entropy Weighted Exp (Norm)',
                'oracle': 'Oracle (Upper Bound)'
            }
            
            for method, name in method_names.items():
                class_acc = results[method][0] / total_samples
                col_acc = results[method][1] / total_samples
                print(f"{name:<30} {class_acc:<12.3f} {col_acc:<12.3f}")
    
    # Print summary for key evaluation points
    print(f"\n\n{'='*100}")
    print("PROGRESSIVE PERFORMANCE SUMMARY")
    print(f"{'='*100}")
    print("Class Accuracy vs Number of Columns:")
    print(f"{'Columns':<8} {'Top-1':<6} {'Random':<6} {'EntRaw':<6} {'EntNorm':<6} {'Margin':<6} {'Var':<6} {'LinRaw':<6} {'LinNorm':<6} {'ExpRaw':<6} {'ExpNorm':<6} {'Oracle':<6}")
    print("-" * 120)
    
    for num_cols in sorted(progressive_results.keys()):
        results_prog, total = progressive_results[num_cols]
        
        top1_acc = results_prog['top1_softmax'][0] / total
        random_acc = results_prog['random_column'][0] / total
        entropy_raw_acc = results_prog['lowest_entropy'][0] / total
        entropy_norm_acc = results_prog['lowest_entropy_normalized'][0] / total
        margin_acc = results_prog['confidence_margin'][0] / total
        variance_acc = results_prog['prediction_variance'][0] / total
        linear_raw_acc = results_prog['entropy_weighted_linear'][0] / total
        linear_norm_acc = results_prog['entropy_weighted_linear_normalized'][0] / total
        exp_raw_acc = results_prog['entropy_weighted_exp'][0] / total
        exp_norm_acc = results_prog['entropy_weighted_exp_normalized'][0] / total
        oracle_acc = results_prog['oracle'][0] / total
        
        print(f"{num_cols:<8} {top1_acc:<6.3f} {random_acc:<6.3f} {entropy_raw_acc:<6.3f} {entropy_norm_acc:<6.3f} {margin_acc:<6.3f} {variance_acc:<6.3f} {linear_raw_acc:<6.3f} {linear_norm_acc:<6.3f} {exp_raw_acc:<6.3f} {exp_norm_acc:<6.3f} {oracle_acc:<6.3f}")
    
    print(f"\nColumn Selection Accuracy vs Number of Columns:")
    print(f"{'Columns':<8} {'Top-1':<6} {'Random':<6} {'EntRaw':<6} {'EntNorm':<6} {'Margin':<6} {'Var':<6} {'LinRaw':<6} {'LinNorm':<6} {'ExpRaw':<6} {'ExpNorm':<6} {'Oracle':<6}")
    print("-" * 120)
    
    for num_cols in sorted(progressive_results.keys()):
        results_prog, total = progressive_results[num_cols]
        
        top1_col = results_prog['top1_softmax'][1] / total
        random_col = results_prog['random_column'][1] / total
        entropy_raw_col = results_prog['lowest_entropy'][1] / total
        entropy_norm_col = results_prog['lowest_entropy_normalized'][1] / total
        margin_col = results_prog['confidence_margin'][1] / total
        variance_col = results_prog['prediction_variance'][1] / total
        linear_raw_col = results_prog['entropy_weighted_linear'][1] / total
        linear_norm_col = results_prog['entropy_weighted_linear_normalized'][1] / total
        exp_raw_col = results_prog['entropy_weighted_exp'][1] / total
        exp_norm_col = results_prog['entropy_weighted_exp_normalized'][1] / total
        oracle_col = results_prog['oracle'][1] / total
        
        print(f"{num_cols:<8} {top1_col:<6.3f} {random_col:<6.3f} {entropy_raw_col:<6.3f} {entropy_norm_col:<6.3f} {margin_col:<6.3f} {variance_col:<6.3f} {linear_raw_col:<6.3f} {linear_norm_col:<6.3f} {exp_raw_col:<6.3f} {exp_norm_col:<6.3f} {oracle_col:<6.3f}")

if __name__ == "__main__":
    main() 
 