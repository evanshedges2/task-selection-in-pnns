import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
from torch.utils.data import DataLoader, Subset
import math
import json
from datetime import datetime

class SimpleCNNColumn(nn.Module):
    """Simple CNN column with lateral connections support"""
    def __init__(self, input_channels=1, num_classes=10, lateral_size=64):
        super().__init__()
        self.input_channels = input_channels
        self.lateral_size = lateral_size
        
        # Main feature extraction
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 28x28 -> 14x14 (or 32x32 -> 16x16)
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 14x14 -> 7x7 (or 16x16 -> 8x8)
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))  # Adaptive pooling to handle different input sizes
        )
        
        # Lateral connection processing
        self.lateral_projection = nn.Linear(128 * 4 * 4, lateral_size)
        
        # Final classifier (includes space for lateral connections)
        self.classifier = nn.Sequential(
            nn.Linear(128 * 4 * 4 + lateral_size, 256),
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
        output = self.classifier(combined_features)
        
        return output, lateral_output

class ProgressiveNN(nn.Module):
    """Progressive NN with 3 columns for sequential tasks"""
    def __init__(self, num_columns=3, classes_per_column=10):
        super().__init__()
        self.num_columns = num_columns
        self.classes_per_column = classes_per_column
        
        # Create columns with appropriate input channels
        # Column 0: MNIST (1 channel)
        # Column 1: Fashion-MNIST (1 channel) 
        # Column 2: CIFAR-10 (3 channels)
        input_channels = [1, 1, 3]
        
        self.columns = nn.ModuleList([
            SimpleCNNColumn(input_channels=input_channels[i], num_classes=classes_per_column) 
            for i in range(num_columns)
        ])
        
    def forward_column(self, x, column_id, lateral_inputs=None):
        """Forward through a specific column with lateral connections"""
        if lateral_inputs is None:
            return self.columns[column_id](x)
        else:
            # Aggregate lateral inputs from previous columns
            if column_id == 0:
                # First column has no lateral input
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
                out, lateral = self.columns[i](col_input)
            else:
                # Use lateral connections from previous columns
                combined_lateral = torch.stack(lateral_outputs, dim=0).mean(dim=0)
                out, lateral = self.columns[i](col_input, combined_lateral)
            
            outputs.append(out)
            lateral_outputs.append(lateral)
        
        return outputs

def create_sequential_datasets(seed=42):
    """Create sequential task datasets: MNIST → Fashion-MNIST → CIFAR-10"""
    
    # Set seed for reproducible dataset loading
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Transforms for different datasets
    mnist_transform = transforms.Compose([
        transforms.Resize((32, 32)),  # Resize to match CIFAR-10 size
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST stats
    ])
    
    fashion_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(), 
        transforms.Normalize((0.2860,), (0.3530,))  # Fashion-MNIST stats
    ])
    
    cifar_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))  # CIFAR-10 stats
    ])
    
    # Load datasets (full datasets, no subsampling)
    mnist_train = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=mnist_transform)
    mnist_test = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=mnist_transform)
    
    fashion_train = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True, transform=fashion_transform)
    fashion_test = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=fashion_transform)
    
    cifar_train = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=cifar_transform)
    cifar_test = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=cifar_transform)
    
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
    
    # Adapt MNIST and Fashion-MNIST for 3-channel processing
    mnist_test_adapted = ChannelAdapter(mnist_test)
    fashion_test_adapted = ChannelAdapter(fashion_test)
    
    train_datasets = [mnist_train, fashion_train, cifar_train]
    test_datasets = [mnist_test_adapted, fashion_test_adapted, cifar_test]
    
    print(f"Sequential Task Setup (Seed {seed}):")
    print(f"Task 0 (MNIST): {len(mnist_train)} train, {len(mnist_test)} test samples")
    print(f"Task 1 (Fashion-MNIST): {len(fashion_train)} train, {len(fashion_test)} test samples")  
    print(f"Task 2 (CIFAR-10): {len(cifar_train)} train, {len(cifar_test)} test samples")
    
    return train_datasets, test_datasets

def train_column(model, task_dataset, column_id, epochs=10, device='cpu', seed=42):
    """Train a specific column on a task"""
    print(f"Training column {column_id} on {device}...")
    
    # Set seeds for reproducible training
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # Create dataloader
    dataloader = DataLoader(task_dataset, batch_size=128, shuffle=True)
    
    # Only train the specific column
    optimizer = optim.Adam(model.columns[column_id].parameters(), lr=0.001, weight_decay=1e-4)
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
                        # Handle channel mismatch: convert data to appropriate channels for each column
                        if model.columns[prev_col].input_channels == 1 and data.shape[1] == 3:
                            # Convert 3-channel to 1-channel by taking mean
                            prev_data = data.mean(dim=1, keepdim=True)
                        elif model.columns[prev_col].input_channels == 3 and data.shape[1] == 1:
                            # Convert 1-channel to 3-channel by repeating
                            prev_data = data.repeat(1, 3, 1, 1)
                        else:
                            prev_data = data
                        
                        if prev_col == 0:
                            _, lateral = model.columns[prev_col](prev_data)
                        else:
                            # Use accumulated lateral inputs
                            combined_prev = torch.stack(lateral_inputs, dim=0).mean(dim=0) if lateral_inputs else None
                            _, lateral = model.columns[prev_col](prev_data, combined_prev)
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
        if epoch % 2 == 0 or epoch == epochs - 1:  # Print every 2 epochs to reduce output
            print(f"  Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}, Acc: {acc:.2f}%")

def compute_entropy(probs):
    """Compute normalized entropy of probability distribution"""
    eps = 1e-10
    probs = probs + eps
    entropy = -torch.sum(probs * torch.log(probs), dim=1)
    # Normalize by log(num_classes) - 10 classes per column
    normalized_entropy = entropy / math.log(10)
    return normalized_entropy

def evaluate_model(model, test_datasets, device='cpu', seed=42):
    """Evaluate model with different column selection strategies"""
    model.eval()
    
    # Set seed for reproducible evaluation
    torch.manual_seed(seed)
    np.random.seed(seed)
    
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
                weighted_probs_linear = torch.zeros(10, device=device)
                for j in range(model.num_columns):
                    weighted_probs_linear += probs[j][i] * weights_linear[j]
                
                linear_pred = torch.argmax(weighted_probs_linear).item()
                linear_column = weights_linear.index(max(weights_linear))
                if linear_pred == true_label:
                    results['entropy_weighted_linear'][0] += 1
                if linear_column == true_task:
                    results['entropy_weighted_linear'][1] += 1
                
                # Method 5: Entropy-weighted marginalization (exponential)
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
                
                # Method 6: Oracle (true task) selection
                oracle_pred = torch.argmax(probs[true_task][i]).item()
                if oracle_pred == true_label:
                    results['oracle'][0] += 1
                results['oracle'][1] += 1  # Oracle always selects correct column
                
                total_samples += 1
    
    # Convert to percentages
    for method in results:
        results[method] = [results[method][0] / total_samples, results[method][1] / total_samples]
    
    return results, total_samples

def run_single_experiment(seed, device):
    """Run a single experiment with given seed"""
    print(f"\n{'='*60}")
    print(f"Running Experiment with Seed {seed}")
    print(f"{'='*60}")
    
    # Create datasets
    train_datasets, test_datasets = create_sequential_datasets(seed=seed)
    
    # Initialize model and move to device
    model = ProgressiveNN(num_columns=3, classes_per_column=10).to(device)
    
    # Train each column sequentially
    task_names = ["MNIST", "Fashion-MNIST", "CIFAR-10"]
    for i in range(3):
        print(f"\nTraining Column {i} on {task_names[i]}")
        print("-" * 40)
        train_column(model, train_datasets[i], column_id=i, epochs=10, device=device, seed=seed+i)
    
    # Evaluate
    print(f"\nEvaluating model...")
    print("-" * 40)
    results, total_samples = evaluate_model(model, test_datasets, device=device, seed=seed)
    
    return results, total_samples

def compute_statistics(all_results):
    """Compute mean, std, and confidence intervals across runs"""
    methods = ['top1_softmax', 'random_column', 'lowest_entropy', 
               'entropy_weighted_linear', 'entropy_weighted_exp', 'oracle']
    
    stats = {}
    for method in methods:
        class_accs = [result[method][0] for result in all_results]
        col_accs = [result[method][1] for result in all_results]
        
        stats[method] = {
            'class_acc_mean': np.mean(class_accs),
            'class_acc_std': np.std(class_accs),
            'col_acc_mean': np.mean(col_accs),
            'col_acc_std': np.std(col_accs),
        }
    
    return stats

def main():
    print("Starting Statistical Validation - Sequential Progressive NN")
    print("=========================================================")
    print("Tasks: MNIST → Fashion-MNIST → CIFAR-10")
    print("Features: Lateral connections, Full datasets, Multiple seeds")
    
    # Set device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"Using Apple MPS GPU acceleration")
    else:
        device = torch.device("cpu")
        print(f"Using CPU (MPS not available)")
    
    # Run multiple experiments with different seeds
    seeds = [42, 123, 456, 789, 999]  # 5 different seeds
    all_results = []
    
    for seed in seeds:
        results, total_samples = run_single_experiment(seed, device)
        all_results.append(results)
    
    # Compute statistics
    stats = compute_statistics(all_results)
    
    # Print final results
    print(f"\n{'='*80}")
    print(f"STATISTICAL SUMMARY ACROSS {len(seeds)} RUNS")
    print(f"Total test samples per run: {total_samples}")
    print(f"{'='*80}")
    print(f"{'Method':<25} {'Class Acc':<20} {'Column Acc':<20}")
    print(f"{'':25} {'Mean ± Std':<20} {'Mean ± Std':<20}")
    print("-" * 80)
    
    method_names = {
        'top1_softmax': 'Top-1 Softmax',
        'random_column': 'Random Column', 
        'lowest_entropy': 'Lowest Entropy',
        'entropy_weighted_linear': 'Entropy Weighted (Linear)',
        'entropy_weighted_exp': 'Entropy Weighted (Exp)',
        'oracle': 'Oracle (Upper Bound)'
    }
    
    for method, name in method_names.items():
        class_mean = stats[method]['class_acc_mean']
        class_std = stats[method]['class_acc_std']
        col_mean = stats[method]['col_acc_mean'] 
        col_std = stats[method]['col_acc_std']
        
        print(f"{name:<25} {class_mean:.3f} ± {class_std:.3f}      {col_mean:.3f} ± {col_std:.3f}")
    
    # Compute statistical significance
    print(f"\n{'='*80}")
    print("STATISTICAL SIGNIFICANCE TESTS")
    print(f"{'='*80}")
    
    # Compare lowest entropy vs top-1 softmax
    entropy_class = [result['lowest_entropy'][0] for result in all_results]
    softmax_class = [result['top1_softmax'][0] for result in all_results]
    entropy_col = [result['lowest_entropy'][1] for result in all_results]
    softmax_col = [result['top1_softmax'][1] for result in all_results]
    
    from scipy import stats as scipy_stats
    
    # Paired t-tests
    t_stat_class, p_val_class = scipy_stats.ttest_rel(entropy_class, softmax_class)
    t_stat_col, p_val_col = scipy_stats.ttest_rel(entropy_col, softmax_col)
    
    print(f"Lowest Entropy vs Top-1 Softmax (Paired t-test):")
    print(f"  Class Accuracy: t={t_stat_class:.3f}, p={p_val_class:.6f}")
    print(f"  Column Accuracy: t={t_stat_col:.3f}, p={p_val_col:.6f}")
    
    if p_val_class < 0.05:
        print(f"  ✅ Class accuracy difference is statistically significant (p < 0.05)")
    else:
        print(f"  ❌ Class accuracy difference is NOT statistically significant (p >= 0.05)")
        
    if p_val_col < 0.05:
        print(f"  ✅ Column accuracy difference is statistically significant (p < 0.05)")
    else:
        print(f"  ❌ Column accuracy difference is NOT statistically significant (p >= 0.05)")
    
    # Save results to JSON
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dict = {
        'timestamp': timestamp,
        'num_runs': len(seeds),
        'seeds': seeds,
        'total_samples_per_run': total_samples,
        'statistics': stats,
        'all_results': all_results,
        'significance_tests': {
            'class_accuracy': {'t_stat': t_stat_class, 'p_value': p_val_class},
            'column_accuracy': {'t_stat': t_stat_col, 'p_value': p_val_col}
        }
    }
    
    with open(f'statistical_results_{timestamp}.json', 'w') as f:
        json.dump(results_dict, f, indent=2)
    
    print(f"\nResults saved to: statistical_results_{timestamp}.json")

if __name__ == "__main__":
    main() 