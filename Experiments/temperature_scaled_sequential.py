import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
from torch.utils.data import DataLoader, Subset
import math

class AdaptiveCNNColumn(nn.Module):
    """Adaptive CNN column for different input types with lateral connections"""
    def __init__(self, input_channels=1, num_classes=10, lateral_size=128):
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
        
        # Temperature parameter for calibration
        self.temperature = nn.Parameter(torch.ones(1))
        
    def forward(self, x, lateral_input=None, apply_temperature=False):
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
        
        # Apply temperature scaling if requested
        if apply_temperature:
            logits = logits / self.temperature
        
        return logits, lateral_output

class ExtendedProgressiveNN(nn.Module):
    """Progressive NN with 13 columns for extended sequential tasks"""
    def __init__(self, num_columns=13):
        super().__init__()
        self.num_columns = num_columns
        
        # Define input channels and classes for each task
        input_channels = [1, 1, 3] + [3] * 10  # 1 for MNIST, 1 for Fashion-MNIST, 3 for CIFAR-10, 3 for each CIFAR-100 task
        classes_per_column = [10] * 13  # 10 classes per column for all tasks
        
        self.columns = nn.ModuleList([
            AdaptiveCNNColumn(
                input_channels=input_channels[i], 
                num_classes=classes_per_column[i],
                lateral_size=128
            ) 
            for i in range(num_columns)
        ])
        
        # Store validation entropy baselines for each column
        self.validation_entropies = {}
        
    def forward_column(self, x, column_id, lateral_inputs=None, apply_temperature=False):
        """Forward through a specific column with lateral connections"""
        if lateral_inputs is None or column_id == 0:
            return self.columns[column_id](x, apply_temperature=apply_temperature)
        else:
            # Combine lateral outputs from all previous columns
            combined_lateral = torch.stack(lateral_inputs[:column_id], dim=0).mean(dim=0)
            return self.columns[column_id](x, combined_lateral, apply_temperature=apply_temperature)
    
    def forward_all_columns(self, x, apply_temperature=False):
        """Forward through all columns and return list of outputs"""
        outputs = []
        lateral_outputs = []
        
        for i in range(self.num_columns):
            # Handle channel mismatch for each column
            if self.columns[i].input_channels == 1 and x.shape[1] == 3:
                # Convert 3-channel to 1-channel by taking mean
                col_input = x.mean(dim=1, keepdim=True)
            elif self.columns[i].input_channels == 3 and x.shape[1] == 1:
                # Convert 1-channel to 3-channel by repeating
                col_input = x.repeat(1, 3, 1, 1)
            else:
                col_input = x
            
            if i == 0:
                # First column
                out, lateral = self.columns[i](col_input, apply_temperature=apply_temperature)
            else:
                # Use lateral connections from previous columns
                combined_lateral = torch.stack(lateral_outputs, dim=0).mean(dim=0)
                out, lateral = self.columns[i](col_input, combined_lateral, apply_temperature=apply_temperature)
            
            outputs.append(out)
            lateral_outputs.append(lateral)
        
        return outputs

def create_extended_sequential_datasets():
    """Create extended sequential task datasets: MNIST → Fashion-MNIST → CIFAR-10 → CIFAR-100 (split into 10 tasks)"""
    
    # Common size for all images
    image_size = 32
    
    # Transforms for different datasets
    mnist_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    fashion_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(), 
        transforms.Normalize((0.2860,), (0.3530,))
    ])
    
    cifar10_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    cifar100_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    # Load datasets
    print("Loading datasets...")
    mnist_train = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=mnist_transform)
    mnist_test = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=mnist_transform)
    
    fashion_train = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True, transform=fashion_transform)
    fashion_test = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=fashion_transform)
    
    cifar10_train = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=cifar10_transform)
    cifar10_test = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=cifar10_transform)
    
    cifar100_train = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=cifar100_transform)
    cifar100_test = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=cifar100_transform)
    
    # Split CIFAR-100 into 10 tasks of 10 classes each
    cifar100_train_subsets = []
    cifar100_test_subsets = []
    
    for task_id in range(10):
        # Classes for this task (0-9, 10-19, 20-29, ..., 90-99)
        start_class = task_id * 10
        end_class = start_class + 10
        task_classes = list(range(start_class, end_class))
        
        # Create class mapping from original labels to 0-9 for this task
        class_mapping = {orig_class: new_class for new_class, orig_class in enumerate(task_classes)}
        
        # Filter train data for this task
        train_indices = [i for i, (_, label) in enumerate(cifar100_train) if label in task_classes]
        test_indices = [i for i, (_, label) in enumerate(cifar100_test) if label in task_classes]
        
        # Create subset with label remapping
        class RemappedSubset:
            def __init__(self, dataset, indices, class_mapping):
                self.dataset = dataset
                self.indices = indices
                self.class_mapping = class_mapping
                
            def __len__(self):
                return len(self.indices)
                
            def __getitem__(self, idx):
                actual_idx = self.indices[idx]
                img, original_label = self.dataset[actual_idx]
                # Remap label from original class to 0-9 range
                new_label = self.class_mapping[original_label]
                return img, new_label
        
        train_subset = RemappedSubset(cifar100_train, train_indices, class_mapping)
        test_subset = RemappedSubset(cifar100_test, test_indices, class_mapping)
        
        cifar100_train_subsets.append(train_subset)
        cifar100_test_subsets.append(test_subset)
    
    # Convert single-channel images to 3-channel for consistency in forward_all_columns
    class ChannelAdapter:
        def __init__(self, dataset, target_channels=3):
            self.dataset = dataset
            self.target_channels = target_channels
            
        def __len__(self):
            return len(self.dataset)
            
        def __getitem__(self, idx):
            img, label = self.dataset[idx]
            if img.shape[0] == 1 and self.target_channels == 3:
                # Convert grayscale to RGB by repeating channels
                img = img.repeat(3, 1, 1)
            return img, label
    
    # Adapt datasets for evaluation (3-channel consistency)
    mnist_test_adapted = ChannelAdapter(mnist_test)
    fashion_test_adapted = ChannelAdapter(fashion_test)
    cifar100_test_adapted = [ChannelAdapter(subset) for subset in cifar100_test_subsets]
    
    # Combine all training and test datasets
    train_datasets = [mnist_train, fashion_train, cifar10_train] + cifar100_train_subsets
    test_datasets = [mnist_test_adapted, fashion_test_adapted, cifar10_test] + cifar100_test_adapted
    
    print("Extended Sequential Task Setup:")
    print(f"Task 0 (MNIST): {len(mnist_train)} train, {len(mnist_test)} test samples")
    print(f"Task 1 (Fashion-MNIST): {len(fashion_train)} train, {len(fashion_test)} test samples")  
    print(f"Task 2 (CIFAR-10): {len(cifar10_train)} train, {len(cifar10_test)} test samples")
    for i, (train_subset, test_subset) in enumerate(zip(cifar100_train_subsets, cifar100_test_subsets)):
        start_class = i * 10
        end_class = start_class + 10
        print(f"Task {i+3} (CIFAR-100 classes {start_class}-{end_class-1}): {len(train_subset)} train, {len(test_subset)} test samples")
    
    return train_datasets, test_datasets

def split_dataset(dataset, val_ratio=0.2):
    """Split dataset into train and validation sets"""
    dataset_size = len(dataset)
    val_size = int(dataset_size * val_ratio)
    train_size = dataset_size - val_size
    
    indices = list(range(dataset_size))
    np.random.shuffle(indices)
    
    train_indices = indices[val_size:]
    val_indices = indices[:val_size]
    
    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)
    
    return train_subset, val_subset

def train_column(model, task_dataset, column_id, epochs=15, device='cpu'):
    """Train a specific column on a task with temperature scaling calibration"""
    print(f"Training column {column_id} on {device}...")
    
    # Split dataset into train/validation
    train_subset, val_subset = split_dataset(task_dataset, val_ratio=0.2)
    
    # Create dataloaders
    train_dataloader = DataLoader(train_subset, batch_size=128, shuffle=True)
    val_dataloader = DataLoader(val_subset, batch_size=128, shuffle=False)
    
    # Use different learning rates for different tasks
    learning_rates = [0.001, 0.001, 0.0005] + [0.0003 - (i * 0.00002) for i in range(10)]
    lr = learning_rates[column_id]
    
    # Only train the specific column (excluding temperature parameter initially)
    model_params = [p for name, p in model.columns[column_id].named_parameters() if 'temperature' not in name]
    optimizer = optim.Adam(model_params, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    # Phase 1: Train the model normally
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, targets) in enumerate(train_dataloader):
            # Move data to device
            data, targets = data.to(device), targets.to(device)
            
            optimizer.zero_grad()
            
            # Forward through column with lateral connections (no temperature scaling during training)
            if column_id == 0:
                outputs, _ = model.columns[column_id](data, apply_temperature=False)
            else:
                # Get lateral inputs from previous columns
                lateral_inputs = []
                with torch.no_grad():
                    for prev_col in range(column_id):
                        # Handle channel mismatch
                        if model.columns[prev_col].input_channels == 1 and data.shape[1] == 3:
                            prev_data = data.mean(dim=1, keepdim=True)
                        elif model.columns[prev_col].input_channels == 3 and data.shape[1] == 1:
                            prev_data = data.repeat(1, 3, 1, 1)
                        else:
                            prev_data = data
                        
                        if prev_col == 0:
                            _, lateral = model.columns[prev_col](prev_data, apply_temperature=False)
                        else:
                            combined_prev = torch.stack(lateral_inputs, dim=0).mean(dim=0) if lateral_inputs else None
                            _, lateral = model.columns[prev_col](prev_data, combined_prev, apply_temperature=False)
                        lateral_inputs.append(lateral)
                
                # Forward current column with lateral inputs
                combined_lateral = torch.stack(lateral_inputs, dim=0).mean(dim=0)
                outputs, _ = model.columns[column_id](data, combined_lateral, apply_temperature=False)
            
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
        
        acc = 100. * correct / total
        print(f"  Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_dataloader):.4f}, Acc: {acc:.2f}%")
    
    # Phase 2: Temperature scaling calibration on validation set
    print(f"  Calibrating temperature for column {column_id}...")
    
    # Optimizer for temperature only
    temp_optimizer = optim.LBFGS([model.columns[column_id].temperature], lr=0.01, max_iter=50)
    
    def temp_loss():
        temp_optimizer.zero_grad()
        total_loss = 0
        total_samples = 0
        
        model.eval()
        with torch.enable_grad():
            for data, targets in val_dataloader:
                data, targets = data.to(device), targets.to(device)
                
                # Get outputs with current temperature
                if column_id == 0:
                    outputs, _ = model.columns[column_id](data, apply_temperature=True)
                else:
                    # Get lateral inputs from previous columns
                    lateral_inputs = []
                    with torch.no_grad():
                        for prev_col in range(column_id):
                            # Handle channel mismatch
                            if model.columns[prev_col].input_channels == 1 and data.shape[1] == 3:
                                prev_data = data.mean(dim=1, keepdim=True)
                            elif model.columns[prev_col].input_channels == 3 and data.shape[1] == 1:
                                prev_data = data.repeat(1, 3, 1, 1)
                            else:
                                prev_data = data
                            
                            if prev_col == 0:
                                _, lateral = model.columns[prev_col](prev_data, apply_temperature=True)
                            else:
                                combined_prev = torch.stack(lateral_inputs, dim=0).mean(dim=0) if lateral_inputs else None
                                _, lateral = model.columns[prev_col](prev_data, combined_prev, apply_temperature=True)
                            lateral_inputs.append(lateral)
                    
                    combined_lateral = torch.stack(lateral_inputs, dim=0).mean(dim=0)
                    outputs, _ = model.columns[column_id](data, combined_lateral, apply_temperature=True)
                
                loss = criterion(outputs, targets)
                total_loss += loss.item() * data.size(0)
                total_samples += data.size(0)
        
        avg_loss = total_loss / total_samples
        avg_loss_tensor = torch.tensor(avg_loss, requires_grad=True)
        avg_loss_tensor.backward()
        return avg_loss_tensor
    
    temp_optimizer.step(temp_loss)
    
    # Phase 3: Compute validation entropy baseline
    print(f"  Computing validation entropy baseline for column {column_id}...")
    
    model.eval()
    entropies = []
    
    with torch.no_grad():
        for data, targets in val_dataloader:
            data, targets = data.to(device), targets.to(device)
            
            # Get calibrated outputs
            if column_id == 0:
                outputs, _ = model.columns[column_id](data, apply_temperature=True)
            else:
                # Get lateral inputs from previous columns
                lateral_inputs = []
                for prev_col in range(column_id):
                    # Handle channel mismatch
                    if model.columns[prev_col].input_channels == 1 and data.shape[1] == 3:
                        prev_data = data.mean(dim=1, keepdim=True)
                    elif model.columns[prev_col].input_channels == 3 and data.shape[1] == 1:
                        prev_data = data.repeat(1, 3, 1, 1)
                    else:
                        prev_data = data
                    
                    if prev_col == 0:
                        _, lateral = model.columns[prev_col](prev_data, apply_temperature=True)
                    else:
                        combined_prev = torch.stack(lateral_inputs, dim=0).mean(dim=0) if lateral_inputs else None
                        _, lateral = model.columns[prev_col](prev_data, combined_prev, apply_temperature=True)
                    lateral_inputs.append(lateral)
                
                combined_lateral = torch.stack(lateral_inputs, dim=0).mean(dim=0)
                outputs, _ = model.columns[column_id](data, combined_lateral, apply_temperature=True)
            
            # Compute entropy for this column's outputs
            probs = torch.softmax(outputs, dim=1)
            batch_entropies = compute_entropy(probs)
            entropies.extend(batch_entropies.cpu().numpy())
    
    # Store average validation entropy for this column
    avg_entropy = np.mean(entropies)
    model.validation_entropies[column_id] = avg_entropy
    
    print(f"  Temperature: {model.columns[column_id].temperature.item():.4f}")
    print(f"  Validation entropy baseline: {avg_entropy:.4f}")

def compute_entropy(probs):
    """Compute normalized entropy of probability distribution"""
    eps = 1e-10
    probs = probs + eps
    entropy = -torch.sum(probs * torch.log(probs), dim=1)
    # Normalize by log(num_classes) - 10 classes per column
    normalized_entropy = entropy / math.log(10)
    return normalized_entropy

def compute_entropy_ratio(entropy, baseline_entropy):
    """Compute ratio of current entropy to baseline entropy"""
    return entropy / (baseline_entropy + 1e-10)

def evaluate_model_with_temperature(model, test_datasets, device='cpu'):
    """Evaluate model with temperature scaling and entropy ratio comparison"""
    model.eval()
    
    # Combine test datasets for mixed evaluation
    all_test_data = []
    true_tasks = []
    
    # Add data from all tasks
    for task_id, task_dataset in enumerate(test_datasets):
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
        'lowest_entropy_ratio': [0, 0],  # New method
        'entropy_weighted_linear': [0, 0],
        'entropy_weighted_linear_ratio': [0, 0],  # New method
        'entropy_weighted_exp': [0, 0],
        'entropy_weighted_exp_ratio': [0, 0],  # New method
        'oracle': [0, 0]
    }
    total_samples = 0
    
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(dataloader):
            # Move data to device
            data, targets = data.to(device), targets.to(device)
            
            batch_size = data.size(0)
            batch_true_tasks = true_tasks[batch_idx*128:(batch_idx+1)*128]
            
            # Get temperature-scaled outputs from all columns
            all_outputs = model.forward_all_columns(data, apply_temperature=True)
            
            # Convert to probabilities
            probs = [torch.softmax(output, dim=1) for output in all_outputs]
            
            # Compute entropies
            entropies = [compute_entropy(prob) for prob in probs]
            
            # Compute entropy ratios using validation baselines
            entropy_ratios = []
            for col_id, entropy in enumerate(entropies):
                if col_id in model.validation_entropies:
                    baseline = model.validation_entropies[col_id]
                    ratio = compute_entropy_ratio(entropy, baseline)
                    entropy_ratios.append(ratio)
                else:
                    # Fallback to raw entropy if no baseline
                    entropy_ratios.append(entropy)
            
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
                
                # Method 3: Lowest entropy column selection (original)
                min_entropy_idx = min(range(model.num_columns), key=lambda j: entropies[j][i])
                entropy_pred = torch.argmax(probs[min_entropy_idx][i]).item()
                if entropy_pred == true_label:
                    results['lowest_entropy'][0] += 1
                if min_entropy_idx == true_task:
                    results['lowest_entropy'][1] += 1
                
                # Method 4: Lowest entropy ratio column selection (NEW)
                min_ratio_idx = min(range(model.num_columns), key=lambda j: entropy_ratios[j][i] if j < len(entropy_ratios) else float('inf'))
                ratio_pred = torch.argmax(probs[min_ratio_idx][i]).item()
                if ratio_pred == true_label:
                    results['lowest_entropy_ratio'][0] += 1
                if min_ratio_idx == true_task:
                    results['lowest_entropy_ratio'][1] += 1
                
                # Method 5: Entropy-weighted marginalization (linear)
                inv_entropies = [1.0 / (entropies[j][i].item() + 1e-10) for j in range(model.num_columns)]
                total_inv = sum(inv_entropies)
                weights_linear = [inv_entropies[j] / total_inv for j in range(model.num_columns)]
                
                # Compute weighted probabilities for each class
                weighted_probs_linear = torch.zeros(10, device=device)
                for j in range(model.num_columns):
                    weighted_probs_linear += probs[j][i] * weights_linear[j]
                
                linear_pred = torch.argmax(weighted_probs_linear).item()
                linear_column = weights_linear.index(max(weights_linear))
                if linear_pred == true_label:
                    results['entropy_weighted_linear'][0] += 1
                if linear_column == true_task:
                    results['entropy_weighted_linear'][1] += 1
                
                # Method 6: Entropy-weighted marginalization (linear) with ratios
                inv_ratios_linear = [1.0 / (entropy_ratios[j][i].item() + 1e-10) for j in range(min(len(entropy_ratios), model.num_columns))]
                # Pad with standard entropy if needed
                while len(inv_ratios_linear) < model.num_columns:
                    col_idx = len(inv_ratios_linear)
                    inv_ratios_linear.append(1.0 / (entropies[col_idx][i].item() + 1e-10))
                
                total_inv_ratio = sum(inv_ratios_linear)
                weights_linear_ratio = [inv_ratios_linear[j] / total_inv_ratio for j in range(model.num_columns)]
                
                # Compute weighted probabilities for each class
                weighted_probs_linear_ratio = torch.zeros(10, device=device)
                for j in range(model.num_columns):
                    weighted_probs_linear_ratio += probs[j][i] * weights_linear_ratio[j]
                
                linear_ratio_pred = torch.argmax(weighted_probs_linear_ratio).item()
                linear_ratio_column = weights_linear_ratio.index(max(weights_linear_ratio))
                if linear_ratio_pred == true_label:
                    results['entropy_weighted_linear_ratio'][0] += 1
                if linear_ratio_column == true_task:
                    results['entropy_weighted_linear_ratio'][1] += 1
                
                # Method 7: Entropy-weighted marginalization (exponential)
                inv_entropies_exp = [min(1.0 / (entropies[j][i].item() + 1e-10), 50.0) for j in range(model.num_columns)]
                exp_inv_entropies = [math.exp(inv_ent) for inv_ent in inv_entropies_exp]
                total_exp = sum(exp_inv_entropies)
                weights_exp = [exp_inv_entropies[j] / total_exp for j in range(model.num_columns)]
                
                # Compute weighted probabilities for each class
                weighted_probs_exp = torch.zeros(10, device=device)
                for j in range(model.num_columns):
                    weighted_probs_exp += probs[j][i] * weights_exp[j]
                
                exp_pred = torch.argmax(weighted_probs_exp).item()
                exp_column = weights_exp.index(max(weights_exp))
                if exp_pred == true_label:
                    results['entropy_weighted_exp'][0] += 1
                if exp_column == true_task:
                    results['entropy_weighted_exp'][1] += 1
                
                # Method 8: Entropy-weighted marginalization (exponential) with ratios
                inv_ratios_exp = [min(1.0 / (entropy_ratios[j][i].item() + 1e-10), 50.0) for j in range(min(len(entropy_ratios), model.num_columns))]
                # Pad with standard entropy if needed
                while len(inv_ratios_exp) < model.num_columns:
                    col_idx = len(inv_ratios_exp)
                    inv_ratios_exp.append(min(1.0 / (entropies[col_idx][i].item() + 1e-10), 50.0))
                
                exp_inv_ratios = [math.exp(inv_ratio) for inv_ratio in inv_ratios_exp]
                total_exp_ratio = sum(exp_inv_ratios)
                weights_exp_ratio = [exp_inv_ratios[j] / total_exp_ratio for j in range(model.num_columns)]
                
                # Compute weighted probabilities for each class
                weighted_probs_exp_ratio = torch.zeros(10, device=device)
                for j in range(model.num_columns):
                    weighted_probs_exp_ratio += probs[j][i] * weights_exp_ratio[j]
                
                exp_ratio_pred = torch.argmax(weighted_probs_exp_ratio).item()
                exp_ratio_column = weights_exp_ratio.index(max(weights_exp_ratio))
                if exp_ratio_pred == true_label:
                    results['entropy_weighted_exp_ratio'][0] += 1
                if exp_ratio_column == true_task:
                    results['entropy_weighted_exp_ratio'][1] += 1
                
                # Method 9: Oracle (true task) selection
                oracle_pred = torch.argmax(probs[true_task][i]).item()
                if oracle_pred == true_label:
                    results['oracle'][0] += 1
                results['oracle'][1] += 1  # Oracle always selects correct column
                
                total_samples += 1
    
    # Print results
    print(f"\nResults on {total_samples} test samples:")
    print("=" * 70)
    print(f"{'Method':<30} {'Class Acc':<12} {'Column Acc':<12}")
    print("-" * 70)
    
    method_names = {
        'top1_softmax': 'Top-1 Softmax',
        'random_column': 'Random Column', 
        'lowest_entropy': 'Lowest Entropy',
        'lowest_entropy_ratio': 'Lowest Entropy Ratio',
        'entropy_weighted_linear': 'Entropy Weighted (Linear)',
        'entropy_weighted_linear_ratio': 'Entropy Weighted (Linear Ratio)',
        'entropy_weighted_exp': 'Entropy Weighted (Exp)',
        'entropy_weighted_exp_ratio': 'Entropy Weighted (Exp Ratio)',
        'oracle': 'Oracle (Upper Bound)'
    }
    
    for method, name in method_names.items():
        class_acc = results[method][0] / total_samples
        col_acc = results[method][1] / total_samples
        print(f"{name:<30} {class_acc:<12.3f} {col_acc:<12.3f}")
    
    return results, total_samples

def evaluate_progressive_with_temperature(model, test_datasets, num_columns_to_use, device='cpu'):
    """Evaluate model with specific number of columns using temperature scaling"""
    model.eval()
    
    # Only use the first num_columns_to_use test datasets
    datasets_to_use = test_datasets[:num_columns_to_use]
    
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
        'lowest_entropy_ratio': [0, 0],
        'entropy_weighted_linear': [0, 0],
        'entropy_weighted_linear_ratio': [0, 0],
        'entropy_weighted_exp': [0, 0],
        'entropy_weighted_exp_ratio': [0, 0],
        'oracle': [0, 0]
    }
    total_samples = 0
    
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(dataloader):
            # Move data to device
            data, targets = data.to(device), targets.to(device)
            
            batch_size = data.size(0)
            batch_true_tasks = true_tasks[batch_idx*128:(batch_idx+1)*128]
            
            # Get temperature-scaled outputs from only the first num_columns_to_use columns
            all_outputs = []
            lateral_outputs = []
            
            for i in range(num_columns_to_use):
                # Handle channel mismatch for each column
                if model.columns[i].input_channels == 1 and data.shape[1] == 3:
                    col_input = data.mean(dim=1, keepdim=True)
                elif model.columns[i].input_channels == 3 and data.shape[1] == 1:
                    col_input = data.repeat(1, 3, 1, 1)
                else:
                    col_input = data
                
                if i == 0:
                    out, lateral = model.columns[i](col_input, apply_temperature=True)
                else:
                    combined_lateral = torch.stack(lateral_outputs, dim=0).mean(dim=0)
                    out, lateral = model.columns[i](col_input, combined_lateral, apply_temperature=True)
                
                all_outputs.append(out)
                lateral_outputs.append(lateral)
            
            # Convert to probabilities
            probs = [torch.softmax(output, dim=1) for output in all_outputs]
            
            # Compute entropies
            entropies = [compute_entropy(prob) for prob in probs]
            
            # Compute entropy ratios using validation baselines
            entropy_ratios = []
            for col_id, entropy in enumerate(entropies):
                if col_id in model.validation_entropies:
                    baseline = model.validation_entropies[col_id]
                    ratio = compute_entropy_ratio(entropy, baseline)
                    entropy_ratios.append(ratio)
                else:
                    entropy_ratios.append(entropy)
            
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
                
                # Method 3: Lowest entropy column selection
                min_entropy_idx = min(range(num_columns_to_use), key=lambda j: entropies[j][i])
                entropy_pred = torch.argmax(probs[min_entropy_idx][i]).item()
                if entropy_pred == true_label:
                    results['lowest_entropy'][0] += 1
                if min_entropy_idx == true_task:
                    results['lowest_entropy'][1] += 1
                
                # Method 4: Lowest entropy ratio column selection
                min_ratio_idx = min(range(min(len(entropy_ratios), num_columns_to_use)), key=lambda j: entropy_ratios[j][i])
                ratio_pred = torch.argmax(probs[min_ratio_idx][i]).item()
                if ratio_pred == true_label:
                    results['lowest_entropy_ratio'][0] += 1
                if min_ratio_idx == true_task:
                    results['lowest_entropy_ratio'][1] += 1
                
                # Method 5: Entropy-weighted marginalization (linear)
                inv_entropies = [1.0 / (entropies[j][i].item() + 1e-10) for j in range(num_columns_to_use)]
                total_inv = sum(inv_entropies)
                weights_linear = [inv_entropies[j] / total_inv for j in range(num_columns_to_use)]
                
                weighted_probs_linear = torch.zeros(10, device=device)
                for j in range(num_columns_to_use):
                    weighted_probs_linear += probs[j][i] * weights_linear[j]
                
                linear_pred = torch.argmax(weighted_probs_linear).item()
                linear_column = weights_linear.index(max(weights_linear))
                if linear_pred == true_label:
                    results['entropy_weighted_linear'][0] += 1
                if linear_column == true_task:
                    results['entropy_weighted_linear'][1] += 1
                
                # Method 6: Entropy-weighted marginalization (linear) with ratios
                available_ratios = min(len(entropy_ratios), num_columns_to_use)
                inv_ratios_linear = [1.0 / (entropy_ratios[j][i].item() + 1e-10) for j in range(available_ratios)]
                # Pad with standard entropy if needed
                for j in range(available_ratios, num_columns_to_use):
                    inv_ratios_linear.append(1.0 / (entropies[j][i].item() + 1e-10))
                
                total_inv_ratio = sum(inv_ratios_linear)
                weights_linear_ratio = [inv_ratios_linear[j] / total_inv_ratio for j in range(num_columns_to_use)]
                
                weighted_probs_linear_ratio = torch.zeros(10, device=device)
                for j in range(num_columns_to_use):
                    weighted_probs_linear_ratio += probs[j][i] * weights_linear_ratio[j]
                
                linear_ratio_pred = torch.argmax(weighted_probs_linear_ratio).item()
                linear_ratio_column = weights_linear_ratio.index(max(weights_linear_ratio))
                if linear_ratio_pred == true_label:
                    results['entropy_weighted_linear_ratio'][0] += 1
                if linear_ratio_column == true_task:
                    results['entropy_weighted_linear_ratio'][1] += 1
                
                # Method 7: Entropy-weighted marginalization (exponential)
                inv_entropies_exp = [min(1.0 / (entropies[j][i].item() + 1e-10), 50.0) for j in range(num_columns_to_use)]
                exp_inv_entropies = [math.exp(inv_ent) for inv_ent in inv_entropies_exp]
                total_exp = sum(exp_inv_entropies)
                weights_exp = [exp_inv_entropies[j] / total_exp for j in range(num_columns_to_use)]
                
                weighted_probs_exp = torch.zeros(10, device=device)
                for j in range(num_columns_to_use):
                    weighted_probs_exp += probs[j][i] * weights_exp[j]
                
                exp_pred = torch.argmax(weighted_probs_exp).item()
                exp_column = weights_exp.index(max(weights_exp))
                if exp_pred == true_label:
                    results['entropy_weighted_exp'][0] += 1
                if exp_column == true_task:
                    results['entropy_weighted_exp'][1] += 1
                
                # Method 8: Entropy-weighted marginalization (exponential) with ratios
                inv_ratios_exp = [min(1.0 / (entropy_ratios[j][i].item() + 1e-10), 50.0) for j in range(available_ratios)]
                # Pad with standard entropy if needed
                for j in range(available_ratios, num_columns_to_use):
                    inv_ratios_exp.append(min(1.0 / (entropies[j][i].item() + 1e-10), 50.0))
                
                exp_inv_ratios = [math.exp(inv_ratio) for inv_ratio in inv_ratios_exp]
                total_exp_ratio = sum(exp_inv_ratios)
                weights_exp_ratio = [exp_inv_ratios[j] / total_exp_ratio for j in range(num_columns_to_use)]
                
                weighted_probs_exp_ratio = torch.zeros(10, device=device)
                for j in range(num_columns_to_use):
                    weighted_probs_exp_ratio += probs[j][i] * weights_exp_ratio[j]
                
                exp_ratio_pred = torch.argmax(weighted_probs_exp_ratio).item()
                exp_ratio_column = weights_exp_ratio.index(max(weights_exp_ratio))
                if exp_ratio_pred == true_label:
                    results['entropy_weighted_exp_ratio'][0] += 1
                if exp_ratio_column == true_task:
                    results['entropy_weighted_exp_ratio'][1] += 1
                
                # Method 9: Oracle (true task) selection
                if true_task < num_columns_to_use:
                    oracle_pred = torch.argmax(probs[true_task][i]).item()
                    if oracle_pred == true_label:
                        results['oracle'][0] += 1
                    results['oracle'][1] += 1
                
                total_samples += 1
    
    return results, total_samples

def main():
    print("Starting Temperature-Scaled Sequential Progressive NN Experiment")
    print("==============================================================")
    print("Tasks: MNIST → Fashion-MNIST → CIFAR-10 → CIFAR-100 (split into 10 tasks)")
    print("Features: Temperature scaling, entropy ratio calibration, lateral connections")
    
    # Set device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"Using Apple MPS GPU acceleration")
    else:
        device = torch.device("cpu")
        print(f"Using CPU (MPS not available)")
    
    # Create datasets
    train_datasets, test_datasets = create_extended_sequential_datasets()
    
    # Initialize model and move to device
    model = ExtendedProgressiveNN(num_columns=13).to(device)
    
    # Store progressive results
    progressive_results = {}
    
    # Train each column sequentially and evaluate progressively
    task_names = ["MNIST", "Fashion-MNIST", "CIFAR-10"] + [f"CIFAR-100 Task {i}" for i in range(10)]
    for i in range(13):
        print(f"\n{'='*60}")
        print(f"Training Column {i} on {task_names[i]}")
        print(f"{'='*60}")
        train_column(model, train_datasets[i], column_id=i, epochs=15, device=device)
        
        # Evaluate with current number of columns
        print(f"\n{'='*40}")
        print(f"Evaluating with {i+1} column(s)")
        print(f"{'='*40}")
        
        results, total_samples = evaluate_progressive_with_temperature(model, test_datasets, i+1, device=device)
        progressive_results[i+1] = (results, total_samples)
        
        # Print current results
        print(f"\nResults with {i+1} column(s) on {total_samples} test samples:")
        print("=" * 80)
        print(f"{'Method':<30} {'Class Acc':<12} {'Column Acc':<12}")
        print("-" * 80)
        
        method_names = {
            'top1_softmax': 'Top-1 Softmax',
            'random_column': 'Random Column', 
            'lowest_entropy': 'Lowest Entropy',
            'lowest_entropy_ratio': 'Lowest Entropy Ratio',
            'entropy_weighted_linear': 'Entropy Weighted (Linear)',
            'entropy_weighted_linear_ratio': 'Entropy Weighted (Linear Ratio)',
            'entropy_weighted_exp': 'Entropy Weighted (Exp)',
            'entropy_weighted_exp_ratio': 'Entropy Weighted (Exp Ratio)',
            'oracle': 'Oracle (Upper Bound)'
        }
        
        for method, name in method_names.items():
            class_acc = results[method][0] / total_samples
            col_acc = results[method][1] / total_samples
            print(f"{name:<30} {class_acc:<12.3f} {col_acc:<12.3f}")
    
    # Final evaluation with temperature scaling
    print(f"\n{'='*60}")
    print("Final Evaluation with Temperature Scaling")
    print(f"{'='*60}")
    
    # Print temperature values
    print("\nLearned Temperature Values:")
    print("-" * 30)
    for i in range(model.num_columns):
        temp_val = model.columns[i].temperature.item()
        baseline_entropy = model.validation_entropies.get(i, 'N/A')
        print(f"Column {i}: T={temp_val:.4f}, Baseline Entropy={baseline_entropy:.4f}" if isinstance(baseline_entropy, float) else f"Column {i}: T={temp_val:.4f}, Baseline Entropy={baseline_entropy}")
    
    results, total_samples = evaluate_model_with_temperature(model, test_datasets, device=device)
    
    # Print summary showing how performance changes with number of columns
    print(f"\n\n{'='*100}")
    print("PROGRESSIVE PERFORMANCE SUMMARY")
    print(f"{'='*100}")
    print("Class Accuracy vs Number of Columns:")
    print(f"{'Columns':<8} {'Top-1':<8} {'Random':<8} {'Entropy':<8} {'E-Ratio':<8} {'Linear':<8} {'L-Ratio':<8} {'Exp':<8} {'E-Ratio':<8} {'Oracle':<8}")
    print("-" * 100)
    
    for num_cols in sorted(progressive_results.keys()):
        results_prog, total = progressive_results[num_cols]
        
        top1_acc = results_prog['top1_softmax'][0] / total
        random_acc = results_prog['random_column'][0] / total
        entropy_acc = results_prog['lowest_entropy'][0] / total
        entropy_ratio_acc = results_prog['lowest_entropy_ratio'][0] / total
        linear_acc = results_prog['entropy_weighted_linear'][0] / total
        linear_ratio_acc = results_prog['entropy_weighted_linear_ratio'][0] / total
        exp_acc = results_prog['entropy_weighted_exp'][0] / total
        exp_ratio_acc = results_prog['entropy_weighted_exp_ratio'][0] / total
        oracle_acc = results_prog['oracle'][0] / total
        
        print(f"{num_cols:<8} {top1_acc:<8.3f} {random_acc:<8.3f} {entropy_acc:<8.3f} {entropy_ratio_acc:<8.3f} {linear_acc:<8.3f} {linear_ratio_acc:<8.3f} {exp_acc:<8.3f} {exp_ratio_acc:<8.3f} {oracle_acc:<8.3f}")
    
    print(f"\nColumn Selection Accuracy vs Number of Columns:")
    print(f"{'Columns':<8} {'Top-1':<8} {'Random':<8} {'Entropy':<8} {'E-Ratio':<8} {'Linear':<8} {'L-Ratio':<8} {'Exp':<8} {'E-Ratio':<8} {'Oracle':<8}")
    print("-" * 100)
    
    for num_cols in sorted(progressive_results.keys()):
        results_prog, total = progressive_results[num_cols]
        
        top1_col = results_prog['top1_softmax'][1] / total
        random_col = results_prog['random_column'][1] / total
        entropy_col = results_prog['lowest_entropy'][1] / total
        entropy_ratio_col = results_prog['lowest_entropy_ratio'][1] / total
        linear_col = results_prog['entropy_weighted_linear'][1] / total
        linear_ratio_col = results_prog['entropy_weighted_linear_ratio'][1] / total
        exp_col = results_prog['entropy_weighted_exp'][1] / total
        exp_ratio_col = results_prog['entropy_weighted_exp_ratio'][1] / total
        oracle_col = results_prog['oracle'][1] / total
        
        print(f"{num_cols:<8} {top1_col:<8.3f} {random_col:<8.3f} {entropy_col:<8.3f} {entropy_ratio_col:<8.3f} {linear_col:<8.3f} {linear_ratio_col:<8.3f} {exp_col:<8.3f} {exp_ratio_col:<8.3f} {oracle_col:<8.3f}")
    
    print(f"\n{'='*70}")
    print("TEMPERATURE SCALING COMPARISON")
    print(f"{'='*70}")
    print("Comparing entropy ratio methods vs standard entropy selection:")
    
    entropy_class = results['lowest_entropy'][0] / total_samples
    entropy_ratio_class = results['lowest_entropy_ratio'][0] / total_samples
    entropy_col = results['lowest_entropy'][1] / total_samples
    entropy_ratio_col = results['lowest_entropy_ratio'][1] / total_samples
    
    linear_class = results['entropy_weighted_linear'][0] / total_samples
    linear_ratio_class = results['entropy_weighted_linear_ratio'][0] / total_samples
    linear_col = results['entropy_weighted_linear'][1] / total_samples
    linear_ratio_col = results['entropy_weighted_linear_ratio'][1] / total_samples
    
    class_improvement = entropy_ratio_class - entropy_class
    col_improvement = entropy_ratio_col - entropy_col
    linear_class_improvement = linear_ratio_class - linear_class
    linear_col_improvement = linear_ratio_col - linear_col
    
    print(f"Lowest Entropy vs Entropy Ratio:")
    print(f"  Class Accuracy: {entropy_class:.3f} → {entropy_ratio_class:.3f} ({class_improvement:+.3f})")
    print(f"  Column Accuracy: {entropy_col:.3f} → {entropy_ratio_col:.3f} ({col_improvement:+.3f})")
    
    print(f"\nLinear Weighting vs Linear Ratio:")
    print(f"  Class Accuracy: {linear_class:.3f} → {linear_ratio_class:.3f} ({linear_class_improvement:+.3f})")
    print(f"  Column Accuracy: {linear_col:.3f} → {linear_ratio_col:.3f} ({linear_col_improvement:+.3f})")

if __name__ == "__main__":
    main() 