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
    
    # Define all available classes - use both MNIST datasets fully
    mnist_classes = [(i, 'mnist') for i in range(10)]
    fashion_classes = [(i, 'fashion') for i in range(10)]  # Separate Fashion-MNIST
    cifar10_classes = [(i, 'cifar10') for i in range(10)]
    cifar100_classes = [(i, 'cifar100') for i in range(100)]
    
    all_classes = mnist_classes + fashion_classes + cifar10_classes + cifar100_classes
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
        fashion_classes_in_task = [cls[0] for cls in task_classes if cls[1] == 'fashion']
        cifar10_classes_in_task = [cls[0] for cls in task_classes if cls[1] == 'cifar10']
        cifar100_classes_in_task = [cls[0] for cls in task_classes if cls[1] == 'cifar100']
        
        task_def = {
            'task_id': task_id,
            'classes': task_classes,
            'mnist_classes': mnist_classes_in_task,
            'fashion_classes': fashion_classes_in_task,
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
                    dataset = base_datasets['mnist_train'] if is_train else base_datasets['mnist_test']
                    for local_class_idx, orig_class in enumerate(task_def['mnist_classes']):
                        # Find samples with this original class
                        for i, (img, label) in enumerate(dataset):
                            if label == orig_class:
                                self.data_items.append((img, local_class_idx))
                
                if task_def['fashion_classes']:
                    fashion_offset = len(task_def['mnist_classes'])
                    dataset = base_datasets['fashion_train'] if is_train else base_datasets['fashion_test']
                    for local_class_idx, orig_class in enumerate(task_def['fashion_classes']):
                        # Find samples with this original class
                        for i, (img, label) in enumerate(dataset):
                            if label == orig_class:
                                self.data_items.append((img, local_class_idx + fashion_offset))
                
                if task_def['cifar10_classes']:
                    cifar10_offset = len(task_def['mnist_classes']) + len(task_def['fashion_classes'])
                    dataset = base_datasets['cifar10_train'] if is_train else base_datasets['cifar10_test']
                    
                    for local_class_idx, orig_class in enumerate(task_def['cifar10_classes']):
                        for i, (img, label) in enumerate(dataset):
                            if label == orig_class:
                                self.data_items.append((img, local_class_idx + cifar10_offset))
                
                if task_def['cifar100_classes']:
                    cifar100_offset = len(task_def['mnist_classes']) + len(task_def['fashion_classes']) + len(task_def['cifar10_classes'])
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
            if task_def['fashion_classes']: datasets_involved.append(f"Fashion({len(task_def['fashion_classes'])})")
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

def compute_gini_coefficient(probs):
    """Compute Gini coefficient for probability distribution concentration"""
    # Sort probabilities in descending order
    sorted_probs = torch.sort(probs, dim=1, descending=True)[0]
    n = sorted_probs.shape[1]
    
    # Compute Gini coefficient for each sample
    gini_coeffs = []
    for i in range(sorted_probs.shape[0]):
        prob_vec = sorted_probs[i]
        index = torch.arange(1, n + 1, dtype=torch.float, device=prob_vec.device)
        gini = (torch.sum((2 * index - n - 1) * prob_vec)) / (n * torch.sum(prob_vec))
        gini_coeffs.append(gini.item())
    
    return gini_coeffs

def compute_effective_num_classes(probs, threshold=0.01):
    """Compute effective number of classes (prediction sharpness)"""
    effective_nums = []
    for i in range(probs.shape[0]):
        effective_num = torch.sum(probs[i] > threshold).float().item()
        effective_nums.append(effective_num)
    return effective_nums

def evaluate_progressive(model, test_datasets, task_definitions, num_columns_to_use, device='cpu'):
    """Evaluate model with advanced task selection methods"""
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
    
    # Track results for each method: [column_correct]
    results = {
        'top1_softmax': 0,
        'lowest_entropy_normalized': 0,
        'confidence_margin': 0,
        'prediction_variance': 0,
        'kl_divergence_uniform': 0,
        'max_class_probability': 0,
        'l2_norm': 0,
        'gini_coefficient': 0,
        'weighted_ensemble': 0,
        'prediction_sharpness': 0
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
            
            # Compute metrics for each method
            
            # 1. Normalized entropies
            normalized_entropies = []
            for j, prob in enumerate(probs):
                eps = 1e-10
                prob_safe = prob + eps
                entropy = -torch.sum(prob_safe * torch.log(prob_safe), dim=1)
                num_classes = tasks_to_use[j]['num_classes']
                normalized_entropy = entropy / math.log(num_classes)
                normalized_entropies.append(normalized_entropy)
            
            # 2. Confidence margins
            margins = []
            for prob in probs:
                sorted_probs = torch.sort(prob, dim=1, descending=True)[0]
                margin = sorted_probs[:, 0] - sorted_probs[:, 1]  # top1 - top2
                margins.append(margin)
            
            # 3. Prediction variances
            variances = []
            for prob in probs:
                variance = torch.var(prob, dim=1)
                variances.append(variance)
            
            # 4. KL divergences from uniform
            kl_divergences = []
            for j, prob in enumerate(probs):
                num_classes = tasks_to_use[j]['num_classes']
                uniform = torch.ones_like(prob) / num_classes
                eps = 1e-10
                kl_div = torch.sum(prob * torch.log((prob + eps) / (uniform + eps)), dim=1)
                kl_divergences.append(kl_div)
            
            # 5. Maximum class probabilities
            max_class_probs = []
            for prob in probs:
                max_prob = torch.max(prob, dim=1)[0]
                max_class_probs.append(max_prob)
            
            # 6. L2 norms
            l2_norms = []
            for prob in probs:
                l2_norm = torch.norm(prob, p=2, dim=1)
                l2_norms.append(l2_norm)
            
            # 7. Gini coefficients (computed per sample)
            gini_coefficients = []
            for prob in probs:
                gini_coeffs = compute_gini_coefficient(prob)
                gini_coefficients.append(gini_coeffs)
            
            # 8. Prediction sharpness (effective number of classes)
            effective_num_classes = []
            for j, prob in enumerate(probs):
                effective_nums = compute_effective_num_classes(prob, threshold=0.01)
                # Convert to sharpness score (higher = more sharp)
                num_classes = tasks_to_use[j]['num_classes']
                sharpness_scores = [num_classes / (eff_num + 1e-10) for eff_num in effective_nums]
                effective_num_classes.append(sharpness_scores)
            
            for i in range(batch_size):
                if total_samples >= len(true_tasks):
                    break
                    
                true_task = batch_true_tasks[i]
                
                # Method 1: Top-1 Softmax
                max_probs = [torch.max(probs[j][i]).item() for j in range(num_columns_to_use)]
                top1_column = max_probs.index(max(max_probs))
                if top1_column == true_task:
                    results['top1_softmax'] += 1
                
                # Method 2: Lowest normalized entropy
                min_norm_entropy_idx = min(range(num_columns_to_use), key=lambda j: normalized_entropies[j][i])
                if min_norm_entropy_idx == true_task:
                    results['lowest_entropy_normalized'] += 1
                
                # Method 3: Confidence margin (highest margin)
                margin_values = [margins[j][i].item() for j in range(num_columns_to_use)]
                max_margin_idx = margin_values.index(max(margin_values))
                if max_margin_idx == true_task:
                    results['confidence_margin'] += 1
                
                # Method 4: Prediction variance (lowest variance = most confident)
                variance_values = [variances[j][i].item() for j in range(num_columns_to_use)]
                min_variance_idx = variance_values.index(min(variance_values))
                if min_variance_idx == true_task:
                    results['prediction_variance'] += 1
                
                # Method 5: KL divergence from uniform (lowest = most peaked)
                kl_values = [kl_divergences[j][i].item() for j in range(num_columns_to_use)]
                min_kl_idx = kl_values.index(min(kl_values))
                if min_kl_idx == true_task:
                    results['kl_divergence_uniform'] += 1
                
                # Method 6: Maximum class probability (highest confidence)
                max_class_values = [max_class_probs[j][i].item() for j in range(num_columns_to_use)]
                max_class_idx = max_class_values.index(max(max_class_values))
                if max_class_idx == true_task:
                    results['max_class_probability'] += 1
                
                # Method 7: L2 norm (highest = most peaked)
                l2_values = [l2_norms[j][i].item() for j in range(num_columns_to_use)]
                max_l2_idx = l2_values.index(max(l2_values))
                if max_l2_idx == true_task:
                    results['l2_norm'] += 1
                
                # Method 8: Gini coefficient (highest = most concentrated)
                gini_values = [gini_coefficients[j][i] for j in range(num_columns_to_use)]
                max_gini_idx = gini_values.index(max(gini_values))
                if max_gini_idx == true_task:
                    results['gini_coefficient'] += 1
                
                # Method 9: Prediction sharpness (highest = sharpest)
                sharpness_values = [effective_num_classes[j][i] for j in range(num_columns_to_use)]
                max_sharpness_idx = sharpness_values.index(max(sharpness_values))
                if max_sharpness_idx == true_task:
                    results['prediction_sharpness'] += 1
                
                # Method 10: Weighted ensemble (combine normalized entropy + margin + max prob)
                # Normalize each metric to [0, 1] range for fair combination
                norm_entropy_scores = [1.0 / (normalized_entropies[j][i].item() + 1e-10) for j in range(num_columns_to_use)]
                norm_entropy_scores = [s / max(norm_entropy_scores) for s in norm_entropy_scores]
                
                margin_scores = [margins[j][i].item() for j in range(num_columns_to_use)]
                margin_scores = [s / max(margin_scores) if max(margin_scores) > 0 else 0 for s in margin_scores]
                
                max_prob_scores = [max_class_probs[j][i].item() for j in range(num_columns_to_use)]
                max_prob_scores = [s / max(max_prob_scores) for s in max_prob_scores]
                
                # Equal weighting for now (could be optimized)
                ensemble_scores = [
                    0.4 * norm_entropy_scores[j] + 0.3 * margin_scores[j] + 0.3 * max_prob_scores[j]
                    for j in range(num_columns_to_use)
                ]
                max_ensemble_idx = ensemble_scores.index(max(ensemble_scores))
                if max_ensemble_idx == true_task:
                    results['weighted_ensemble'] += 1
                
                total_samples += 1
    
    return results, total_samples

def main():
    print("Starting Advanced Task Selection Experiment")
    print("==========================================")
    print("Testing 10 advanced methods for progressive neural network task selection")
    print("130 total classes: 10 MNIST + 10 Fashion-MNIST + 10 CIFAR-10 + 100 CIFAR-100")
    print("Focus: Column selection accuracy only")
    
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
        if task_definitions[i]['fashion_classes']: 
            datasets_info.append(f"Fashion({len(task_definitions[i]['fashion_classes'])})")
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
            print(f"\nColumn Selection Accuracy with {i+1} column(s) on {total_samples} test samples:")
            print("=" * 80)
            print(f"{'Method':<30} {'Accuracy':<12}")
            print("-" * 80)
            
            method_names = {
                'top1_softmax': 'Top-1 Softmax',
                'lowest_entropy_normalized': 'Lowest Entropy (Normalized)',
                'confidence_margin': 'Confidence Margin',
                'prediction_variance': 'Prediction Variance',
                'kl_divergence_uniform': 'KL Divergence from Uniform',
                'max_class_probability': 'Max Class Probability',
                'l2_norm': 'L2 Norm of Probabilities',
                'gini_coefficient': 'Gini Coefficient',
                'weighted_ensemble': 'Weighted Ensemble',
                'prediction_sharpness': 'Prediction Sharpness'
            }
            
            for method, name in method_names.items():
                accuracy = results[method] / total_samples
                print(f"{name:<30} {accuracy:<12.3f}")
    
    # Print summary for key evaluation points
    print(f"\n\n{'='*120}")
    print("PROGRESSIVE COLUMN SELECTION ACCURACY SUMMARY")
    print(f"{'='*120}")
    print(f"{'Cols':<4} {'Top1':<6} {'Entropy':<7} {'Margin':<6} {'Var':<6} {'KL':<6} {'MaxP':<6} {'L2':<6} {'Gini':<6} {'Ensemble':<8} {'Sharp':<6}")
    print("-" * 120)
    
    for num_cols in sorted(progressive_results.keys()):
        results_prog, total = progressive_results[num_cols]
        
        top1_acc = results_prog['top1_softmax'] / total
        entropy_acc = results_prog['lowest_entropy_normalized'] / total
        margin_acc = results_prog['confidence_margin'] / total
        variance_acc = results_prog['prediction_variance'] / total
        kl_acc = results_prog['kl_divergence_uniform'] / total
        max_prob_acc = results_prog['max_class_probability'] / total
        l2_acc = results_prog['l2_norm'] / total
        gini_acc = results_prog['gini_coefficient'] / total
        ensemble_acc = results_prog['weighted_ensemble'] / total
        sharp_acc = results_prog['prediction_sharpness'] / total
        
        print(f"{num_cols:<4} {top1_acc:<6.3f} {entropy_acc:<7.3f} {margin_acc:<6.3f} {variance_acc:<6.3f} {kl_acc:<6.3f} {max_prob_acc:<6.3f} {l2_acc:<6.3f} {gini_acc:<6.3f} {ensemble_acc:<8.3f} {sharp_acc:<6.3f}")

if __name__ == "__main__":
    main() 