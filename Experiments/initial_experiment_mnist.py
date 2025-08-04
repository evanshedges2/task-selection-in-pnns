import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
from torch.utils.data import DataLoader, Subset
import math

class SimpleMLPColumn(nn.Module):
    """Simple MLP column: 784 -> 128 -> 64 -> 5"""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 5)
        )
    
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        return self.layers(x)

class ProgressiveNN(nn.Module):
    """Simple Progressive NN with 2 columns"""
    def __init__(self):
        super().__init__()
        self.column1 = SimpleMLPColumn()
        self.column2 = SimpleMLPColumn()
        
    def forward_column(self, x, column_id):
        if column_id == 0:
            return self.column1(x)
        else:
            return self.column2(x)
    
    def forward_all_columns(self, x):
        """Forward through all columns and return list of outputs"""
        out1 = self.column1(x)
        out2 = self.column2(x)
        return [out1, out2]

def create_task_datasets():
    """Split MNIST into 2 tasks: {0,1,2,3,4} and {5,6,7,8,9}"""
    transform = transforms.Compose([transforms.ToTensor()])
    
    # Load full MNIST dataset
    train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    # Split into tasks
    task1_train_indices = [i for i, (_, label) in enumerate(train_dataset) if label in [0,1,2,3,4]]
    task2_train_indices = [i for i, (_, label) in enumerate(train_dataset) if label in [5,6,7,8,9]]
    
    task1_test_indices = [i for i, (_, label) in enumerate(test_dataset) if label in [0,1,2,3,4]]
    task2_test_indices = [i for i, (_, label) in enumerate(test_dataset) if label in [5,6,7,8,9]]
    
    # Create task datasets
    task1_train = Subset(train_dataset, task1_train_indices)
    task2_train = Subset(train_dataset, task2_train_indices)
    task1_test = Subset(test_dataset, task1_test_indices)
    task2_test = Subset(test_dataset, task2_test_indices)
    
    return task1_train, task2_train, task1_test, task2_test

def relabel_for_task(dataset, task_id):
    """Relabel dataset for task: Task 1: 0-4 -> 0-4, Task 2: 5-9 -> 0-4"""
    new_dataset = []
    for data, label in dataset:
        if task_id == 0:  # Task 1: keep labels 0-4 as is
            new_label = label
        else:  # Task 2: map 5-9 to 0-4
            new_label = label - 5
        new_dataset.append((data, new_label))
    return new_dataset

def train_column(model, task_dataset, column_id, epochs=5):
    """Train a specific column on a task"""
    print(f"Training column {column_id}...")
    
    # Relabel dataset for this task
    relabeled_data = relabel_for_task(task_dataset, column_id)
    
    # Create dataloader
    dataloader = DataLoader(relabeled_data, batch_size=64, shuffle=True)
    
    # Only train the specific column
    if column_id == 0:
        params = model.column1.parameters()
    else:
        params = model.column2.parameters()
    
    optimizer = optim.Adam(params, lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, (data, targets) in enumerate(dataloader):
            optimizer.zero_grad()
            outputs = model.forward_column(data, column_id)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        print(f"  Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")

def compute_entropy(probs):
    """Compute normalized entropy of probability distribution"""
    # Add small epsilon to avoid log(0)
    eps = 1e-10
    probs = probs + eps
    entropy = -torch.sum(probs * torch.log(probs), dim=1)
    # Normalize by log(num_classes) - here we have 5 classes per column
    normalized_entropy = entropy / math.log(5)
    return normalized_entropy

def evaluate_model(model, test_datasets):
    """Evaluate model with different column selection strategies"""
    model.eval()
    
    # Combine test datasets for mixed evaluation
    all_test_data = []
    true_tasks = []
    
    # Add task 1 data
    task1_relabeled = relabel_for_task(test_datasets[0], 0)
    for data, label in task1_relabeled:
        all_test_data.append((data, label))
        true_tasks.append(0)  # True task ID
    
    # Add task 2 data  
    task2_relabeled = relabel_for_task(test_datasets[1], 1)
    for data, label in task2_relabeled:
        all_test_data.append((data, label))
        true_tasks.append(1)  # True task ID
    
    # Shuffle the combined data
    combined = list(zip(all_test_data, true_tasks))
    np.random.shuffle(combined)
    all_test_data, true_tasks = zip(*combined)
    
    dataloader = DataLoader(all_test_data, batch_size=64, shuffle=False)
    
    # Track results for each method: [class_correct, column_correct]
    results = {
        'top1_softmax': [0, 0],
        'random_column': [0, 0], 
        'lowest_entropy': [0, 0],
        'confidence_margin': [0, 0],
        'prediction_variance': [0, 0],
        'entropy_weighted_linear': [0, 0],
        'entropy_weighted_exp': [0, 0],
        'oracle': [0, 0]
    }
    total_samples = 0
    
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(dataloader):
            batch_size = data.size(0)
            batch_true_tasks = true_tasks[batch_idx*64:(batch_idx+1)*64]
            
            # Get outputs from all columns
            all_outputs = model.forward_all_columns(data)
            
            # Convert to probabilities
            probs = [torch.softmax(output, dim=1) for output in all_outputs]
            
            # Compute entropies
            entropies = [compute_entropy(prob) for prob in probs]
            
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
                
                # Method 1: Top-1 Softmax (highest probability across all columns)
                max_probs = [torch.max(probs[j][i]).item() for j in range(2)]
                top1_column = 0 if max_probs[0] > max_probs[1] else 1
                top1_class = torch.argmax(probs[top1_column][i]).item()
                if top1_class == true_label:
                    results['top1_softmax'][0] += 1
                if top1_column == true_task:
                    results['top1_softmax'][1] += 1
                
                # Method 2: Random column selection
                random_column = np.random.choice([0, 1])
                random_pred = torch.argmax(probs[random_column][i]).item()
                if random_pred == true_label:
                    results['random_column'][0] += 1
                if random_column == true_task:
                    results['random_column'][1] += 1
                
                # Method 3: Lowest entropy column selection
                entropy_column = 0 if entropies[0][i] < entropies[1][i] else 1
                entropy_pred = torch.argmax(probs[entropy_column][i]).item()
                if entropy_pred == true_label:
                    results['lowest_entropy'][0] += 1
                if entropy_column == true_task:
                    results['lowest_entropy'][1] += 1
                
                # Method 4: Confidence margin (highest margin between top-2 predictions)
                margin_values = [margins[j][i].item() for j in range(2)]
                margin_column = 0 if margin_values[0] > margin_values[1] else 1
                margin_pred = torch.argmax(probs[margin_column][i]).item()
                if margin_pred == true_label:
                    results['confidence_margin'][0] += 1
                if margin_column == true_task:
                    results['confidence_margin'][1] += 1
                
                # Method 5: Prediction variance (lowest variance = most confident)
                variance_values = [variances[j][i].item() for j in range(2)]
                variance_column = 0 if variance_values[0] < variance_values[1] else 1
                variance_pred = torch.argmax(probs[variance_column][i]).item()
                if variance_pred == true_label:
                    results['prediction_variance'][0] += 1
                if variance_column == true_task:
                    results['prediction_variance'][1] += 1
                
                # Method 6: Entropy-weighted marginalization (linear)
                inv_entropies = [1.0 / (entropies[j][i].item() + 1e-10) for j in range(2)]
                total_inv = sum(inv_entropies)
                weights_linear = [inv_entropies[j] / total_inv for j in range(2)]
                
                # Compute weighted probabilities for each class
                weighted_probs_linear = torch.zeros(5)
                for j in range(2):
                    weighted_probs_linear += probs[j][i] * weights_linear[j]
                
                linear_pred = torch.argmax(weighted_probs_linear).item()
                linear_column = torch.argmax(torch.tensor(weights_linear)).item()
                if linear_pred == true_label:
                    results['entropy_weighted_linear'][0] += 1
                if linear_column == true_task:
                    results['entropy_weighted_linear'][1] += 1
                
                # Method 7: Entropy-weighted marginalization (exponential)
                # Cap the inverse entropy to prevent overflow
                inv_entropies_exp = [min(1.0 / (entropies[j][i].item() + 1e-10), 50.0) for j in range(2)]
                exp_inv_entropies = [math.exp(inv_ent) for inv_ent in inv_entropies_exp]
                total_exp = sum(exp_inv_entropies)
                weights_exp = [exp_inv_entropies[j] / total_exp for j in range(2)]
                
                # Compute weighted probabilities for each class
                weighted_probs_exp = torch.zeros(5)
                for j in range(2):
                    weighted_probs_exp += probs[j][i] * weights_exp[j]
                
                exp_pred = torch.argmax(weighted_probs_exp).item()
                exp_column = torch.argmax(torch.tensor(weights_exp)).item()
                if exp_pred == true_label:
                    results['entropy_weighted_exp'][0] += 1
                if exp_column == true_task:
                    results['entropy_weighted_exp'][1] += 1
                
                # Method 8: Oracle (true task) selection
                oracle_pred = torch.argmax(probs[true_task][i]).item()
                if oracle_pred == true_label:
                    results['oracle'][0] += 1
                results['oracle'][1] += 1  # Oracle always selects correct column
                
                total_samples += 1
    
    # Print results
    print(f"\nResults on {total_samples} test samples:")
    print("=" * 60)
    print(f"{'Method':<25} {'Class Acc':<12} {'Column Acc':<12}")
    print("-" * 60)
    
    method_names = {
        'top1_softmax': 'Top-1 Softmax',
        'random_column': 'Random Column', 
        'lowest_entropy': 'Lowest Entropy',
        'confidence_margin': 'Confidence Margin',
        'prediction_variance': 'Prediction Variance',
        'entropy_weighted_linear': 'Entropy Weighted (Linear)',
        'entropy_weighted_exp': 'Entropy Weighted (Exp)',
        'oracle': 'Oracle (Upper Bound)'
    }
    
    for method, name in method_names.items():
        class_acc = results[method][0] / total_samples
        col_acc = results[method][1] / total_samples
        print(f"{name:<25} {class_acc:<12.3f} {col_acc:<12.3f}")

def main():
    print("Starting Simple Progressive NN Experiment")
    print("=========================================")
    
    # Create datasets
    task1_train, task2_train, task1_test, task2_test = create_task_datasets()
    print(f"Task 1 training samples: {len(task1_train)}")
    print(f"Task 2 training samples: {len(task2_train)}")
    
    # Initialize model
    model = ProgressiveNN()
    
    # Train column 1 on task 1
    train_column(model, task1_train, column_id=0, epochs=3)
    
    # Train column 2 on task 2  
    train_column(model, task2_train, column_id=1, epochs=3)
    
    # Evaluate
    print("\nEvaluating model...")
    evaluate_model(model, [task1_test, task2_test])

if __name__ == "__main__":
    main()
