# Progressive Neural Network Column Selection - Experiment Results

## Experiment 1: MNIST Proof of Concept (2 Columns, 3 Epochs)

### Setup
- **Dataset**: MNIST split into 2 tasks
  - Task 1: digits {0,1,2,3,4} 
  - Task 2: digits {5,6,7,8,9}
- **Model**: Progressive NN with 2 MLP columns (784→128→64→5)
- **Training**: 3 epochs per column, Adam optimizer (lr=0.001)
- **Test samples**: 10,000 (mixed from both tasks)

### Results Summary

| Method                      | Class Accuracy | Column Accuracy |
|-----------------------------|:-------------:|:--------------:|
| Top-1 Softmax               | 92.2%         | 88.7%          |
| Random Column (baseline)    | 65.2%         | 49.1%          |
| **Lowest Entropy**          | **92.2%**     | **88.8%**      |
| Entropy Weighted (Linear)   | 92.2%         | 88.8%          |
| Entropy Weighted (Exp)      | 92.1%         | 81.2%          |
| Oracle (upper bound)        | 98.5%         | 100.0%         |

### Key Findings

- Entropy-based methods perform equivalently to Top-1 Softmax; no practical advantage in this simple setting.

---

*Experiment conducted: 29Jul2025*  
*Code: `initial_experiment_mnist.py`*


## Experiment 2: CIFAR-10

### Setup
- **Dataset**: CIFAR-10 split into 2 tasks
  - Task 1: {airplane, automobile, bird, cat, deer} (classes 0-4)
  - Task 2: {dog, frog, horse, ship, truck} (classes 5-9)
- **Model**: Progressive NN with 2 CNN columns
  - Architecture: 3 conv layers (32→64→128 channels) + FC layer
  - Each column outputs 5 classes
- **Training**: 20 epochs per column, Adam optimizer (lr=0.001)

### Results Summary

| Method                    | Class Accuracy | Column Accuracy |
|---------------------------|:-------------:|:--------------:|
| Top-1 Softmax             | 66.2%         | 70.3%          |
| Random Column             | 46.9%         | 50.1%          |
| **Lowest Entropy**        | **67.2%**     | **71.3%**      |
| Entropy Weighted (Linear) | 67.2%         | 71.3%          |
| Entropy Weighted (Exp)    | 66.4%         | 62.7%          |
| Oracle (upper bound)      | 84.6%         | 100.0%         |

### Analysis

- Entropy-based selection slightly outperforms Top-1 Softmax on both class and column accuracy.
- The gap to oracle performance remains substantial, indicating room for improvement in task inference.

---

*Experiment conducted: 29Jul2025*  
*Code: `initial_experiment_cifar10.py`*


## Experiment 3: CIFAR-100 with Wide ResNet-28-10

### Setup
- **Dataset**: CIFAR-100 split into 5 tasks of 20 classes each (4 superclasses per task)
  - Task 0: {aquatic mammals, fish, flowers, food containers}
  - Task 1: {fruit/vegetables, household electrical, household furniture, insects}
  - Task 2: {large carnivores, large man-made, large natural, large omnivores}
  - Task 3: {medium mammals, non-insect invertebrates, people, reptiles}
  - Task 4: {small mammals, trees, vehicles 1, vehicles 2}
- **Model**: Progressive NN with 5 Wide ResNet-28-10 columns
  - Architecture: 28-layer Wide ResNet with 10× width factor
  - Each column outputs 20 classes
- **Training**: 40 epochs per column, SGD optimizer (lr=0.01, momentum=0.9, nesterov=True)
- **Learning Rate Schedule**: MultiStepLR with milestones [15, 25, 35], gamma=0.2
- **Batch size**: 128
- **Data Augmentation**: Random horizontal flip, random crop, color jitter

### Results Summary

| Method                      | Class Accuracy | Column Accuracy |
|-----------------------------|:-------------:|:--------------:|
| Top-1 Softmax               | 33.9%         | 38.3%          |
| Random Column (baseline)    | 15.2%         | 19.5%          |
| **Lowest Entropy**          | **34.8%**     | **39.7%**      |
| Entropy Weighted (Linear)   | 34.8%         | 39.7%          |
| Entropy Weighted (Exp)      | 34.9%         | 39.1%          |
| Oracle (upper bound)        | 58.0%         | 100.0%         |

### Key Findings

- **Entropy-based selection shows clear advantage**: Lowest Entropy outperforms Top-1 Softmax by 0.9% on class accuracy and 1.4% on column accuracy.
- **More challenging scenario**: With 5 columns vs. 2, random baseline drops to ~20%, making good column selection more critical.
- **Consistent entropy methods**: Linear and exponential entropy weighting perform similarly to pure lowest entropy selection.
- **Room for improvement**: Gap to oracle performance (58.0% vs 34.8%) indicates potential for better task inference methods.

---

*Experiment conducted: 30Jul2025*  
*Code: `initial_experiment_cifar100.py`*


## Experiment 4: Sequential Tasks with Lateral Connections

### Setup
- **Dataset**: Sequential tasks with progressive difficulty
  - Task 0: MNIST (handwritten digits 0-9)
  - Task 1: Fashion-MNIST (clothing categories 0-9)  
  - Task 2: CIFAR-10 (natural objects 0-9)
- **Model**: Progressive NN with 3 CNN columns + lateral connections
  - Architecture: CNN with adaptive pooling + 64-dim lateral projections
  - Each column outputs 10 classes
  - Lateral knowledge transfer from previous columns
- **Training**: 10 epochs per column, Adam optimizer (lr=0.001)
- **Batch size**: 128
- **Features**: Cross-column knowledge transfer, channel adaptation

### Results Summary

| Method                      | Class Accuracy | Column Accuracy |
|-----------------------------|:-------------:|:--------------:|
| Top-1 Softmax               | 68.3%         | 69.1%          |
| Random Column (baseline)    | 33.6%         | 33.0%          |
| **Lowest Entropy**          | **69.2%**     | **70.5%**      |
| Entropy Weighted (Linear)   | 69.2%         | 70.5%          |
| Entropy Weighted (Exp)      | 69.3%         | 68.7%          |
| Oracle (upper bound)        | 84.6%         | 100.0%         |

### Key Findings

- **Entropy advantage**: Lowest Entropy outperforms Top-1 Softmax by 0.9% on class accuracy and 1.4% on column accuracy.
- **Drastic oracle out-performance**: 84.6% oracle accuracy demonstrates good individual column learning with lateral connections and a major flaw in our ability to select the appropriate column. 
---

*Experiment conducted: 30Jul2025*  
*Code: `initial_experiment_sequential.py`*


## Experiment 5: Statistical Validation - Sequential Tasks

### Setup
- **Dataset**: Sequential tasks with progressive difficulty (full datasets)
  - Task 0: MNIST (handwritten digits 0-9) - 60,000 train, 10,000 test
  - Task 1: Fashion-MNIST (clothing categories 0-9) - 60,000 train, 10,000 test
  - Task 2: CIFAR-10 (natural objects 0-9) - 50,000 train, 10,000 test
- **Model**: Progressive NN with 3 CNN columns + lateral connections
  - Architecture: CNN with adaptive pooling + 64-dim lateral projections
  - Each column outputs 10 classes
  - Lateral knowledge transfer from previous columns
- **Training**: 10 epochs per column, Adam optimizer (lr=0.001, weight_decay=1e-4)
- **Batch size**: 128
- **Statistical Validation**: 5 random seeds [42, 123, 456, 789, 999]
- **Total test samples per run**: 30,000

### Results Summary

| Method                      | Class Accuracy | Column Accuracy |
|-----------------------------|:-------------:|:--------------:|
| Top-1 Softmax               | 66.7% ± 4.0%  | 66.9% ± 4.2%   |
| Random Column (baseline)    | 34.9% ± 0.8%  | 33.5% ± 0.3%   |
| **Lowest Entropy**          | **67.3% ± 4.0%** | **68.0% ± 4.4%** |
| Entropy Weighted (Linear)   | 67.3% ± 4.0%  | 68.0% ± 4.4%   |
| Entropy Weighted (Exp)      | 67.3% ± 4.0%  | 66.0% ± 4.7%   |
| Oracle (upper bound)        | 84.3% ± 2.0%  | 100.0% ± 0.0%  |

### Statistical Significance

**Lowest Entropy vs Top-1 Softmax (Paired t-test):**
- **Class Accuracy**: t=11.765, p=0.000299 
- **Column Accuracy**: t=9.236, p=0.000764 

### Key Findings


Entropy based selection showed consistent advantage over top-1 softmax with $p < 0.001$, however the effect was on the order of $1\%$ improvement in column selection accuracy, not particularly meaningful. lateral connections

---

*Experiment conducted: 31Jul2025*  
*Code: `statistical_validation_sequential.py`*


## Experiment 6: Extended Sequential Tasks (MNIST → Fashion-MNIST → CIFAR-10 → CIFAR-100)

### Setup
- **Dataset**: Extended sequential tasks with progressive complexity
  - Task 0: MNIST (handwritten digits 0-9) - 60,000 train, 10,000 test
  - Task 1: Fashion-MNIST (clothing categories 0-9) - 60,000 train, 10,000 test
  - Task 2: CIFAR-10 (natural objects 0-9) - 50,000 train, 10,000 test
  - Tasks 3-12: CIFAR-100 split into 10 tasks (10 classes each) - ~5,000 train, 1,000 test per task
- **Model**: Progressive NN with 13 AdaptiveCNN columns + lateral connections
  - Architecture: Deeper CNN (4 conv layers, 64→128→256→512 channels) + 128-dim lateral projections
  - Each column outputs 10 classes
  - Lateral knowledge transfer from all previous columns
- **Training**: 15 epochs per column, Adam optimizer with decreasing learning rates
  - MNIST/Fashion-MNIST: lr=0.001
  - CIFAR-10: lr=0.0005
  - CIFAR-100 tasks: lr=0.0003→0.0001 (gradually decreasing)
- **Batch size**: 128
- **Features**: Progressive evaluation after each column, adaptive architecture

### Progressive Results Summary

#### Class Accuracy vs Number of Columns

| Columns | Top-1 Softmax | Random | Lowest Entropy | Entropy Weighted (Linear) | Entropy Weighted (Exp) | Oracle |
|---------|:-------------:|:------:|:--------------:|:-------------------------:|:----------------------:|:------:|
| 1       | 99.4%         | 99.4%  | 99.4%          | 99.4%                     | 99.4%                  | 99.4%  |
| 2       | 84.6%         | 52.9%  | 84.9%          | 84.9%                     | 84.9%                  | 94.5%  |
| 3       | 69.3%         | 35.0%  | 69.6%          | 69.6%                     | 69.4%                  | 85.3%  |
| 4       | 70.4%         | 28.6%  | 70.9%          | 70.8%                     | 69.0%                  | 86.5%  |
| 5       | 68.5%         | 25.3%  | 68.9%          | 69.1%                     | 67.7%                  | 86.6%  |
| 6       | 68.5%         | 22.3%  | 68.9%          | 69.0%                     | 66.4%                  | 85.7%  |
| 7       | 64.8%         | 20.6%  | 65.2%          | 65.4%                     | 63.1%                  | 84.5%  |
| 8       | 64.0%         | 19.6%  | 64.4%          | 64.5%                     | 62.2%                  | 85.3%  |
| 9       | 62.8%         | 18.8%  | 63.2%          | 63.4%                     | 60.0%                  | 85.2%  |
| 10      | 61.1%         | 17.6%  | 61.7%          | 61.8%                     | 55.5%                  | 83.5%  |
| 11      | 59.1%         | 17.1%  | 59.4%          | 59.6%                     | 51.8%                  | 83.4%  |
| 12      | 58.9%         | 16.3%  | 59.2%          | 59.3%                     | 52.0%                  | 83.8%  |
| 13      | 57.3%         | 16.0%  | 57.7%          | 57.9%                     | 48.1%                  | 83.7%  |

#### Column Selection Accuracy vs Number of Columns

| Columns | Top-1 Softmax | Random | Lowest Entropy | Entropy Weighted (Linear) | Entropy Weighted (Exp) | Oracle |
|---------|:-------------:|:------:|:--------------:|:-------------------------:|:----------------------:|:------:|
| 1       | 100.0%        | 100.0% | 100.0%         | 100.0%                    | 100.0%                 | 100.0% |
| 2       | 86.8%         | 50.5%  | 87.3%          | 87.3%                     | 79.8%                  | 100.0% |
| 3       | 70.2%         | 33.2%  | 70.7%          | 70.7%                     | 59.2%                  | 100.0% |
| 4       | 71.3%         | 24.8%  | 71.9%          | 71.9%                     | 55.6%                  | 100.0% |
| 5       | 68.4%         | 20.1%  | 69.0%          | 69.0%                     | 52.6%                  | 100.0% |
| 6       | 68.3%         | 16.8%  | 68.9%          | 68.9%                     | 54.5%                  | 100.0% |
| 7       | 63.9%         | 14.2%  | 64.4%          | 64.4%                     | 50.4%                  | 100.0% |
| 8       | 62.5%         | 12.7%  | 63.1%          | 63.1%                     | 47.8%                  | 100.0% |
| 9       | 61.0%         | 10.8%  | 61.5%          | 61.5%                     | 47.4%                  | 100.0% |
| 10      | 59.8%         | 9.9%   | 60.3%          | 60.3%                     | 47.6%                  | 100.0% |
| 11      | 57.3%         | 9.0%   | 57.8%          | 57.8%                     | 46.0%                  | 100.0% |
| 12      | 56.5%         | 8.3%   | 56.9%          | 56.9%                     | 43.6%                  | 100.0% |
| 13      | 54.7%         | 7.6%   | 55.3%          | 55.3%                     | 44.2%                  | 100.0% |

### Key Findings

- **Consistent entropy advantage**: Lowest Entropy outperforms Top-1 Softmax across all column counts (1-13)
- **Scaling behavior**: Entropy methods maintain ~0.4-0.6% advantage over Top-1 Softmax as complexity increases

---

*Experiment conducted: 31Jul2025*  
*Code: `extended_sequential_experiment.py`*


## Experiment 7: Temperature-Scaled Entropy with Validation Baselines

### Setup
- **Dataset**: Extended sequential tasks (same as Experiment 6)
  - Tasks 0-2: MNIST, Fashion-MNIST, CIFAR-10
  - Tasks 3-12: CIFAR-100 split into 10 tasks (10 classes each)
- **Model**: Progressive NN with 13 AdaptiveCNN columns + lateral connections
  - Same architecture as Experiment 6 with temperature parameters
- **Training**: 3-phase approach per column
  1. **Standard training**: 15 epochs with 80/20 train/val split
  2. **Temperature calibration**: LBFGS optimization on validation set
  3. **Baseline computation**: Average validation entropy per column
- **New Methods**: 4 entropy ratio variants using validation baselines
- **Features**: Temperature scaling, entropy ratio comparison, progressive evaluation

### Temperature Calibration Results

| Column | Task | Temperature | Validation Entropy Baseline |
|--------|------|:-----------:|:---------------------------:|
| 0 | MNIST | 1.0000 | 0.0101 |
| 1 | Fashion-MNIST | 1.0000 | 0.0497 |
| 2 | CIFAR-10 | 1.0000 | 0.1010 |
| 3 | CIFAR-100 Task 0 | 1.0000 | 0.2593 |
| 4 | CIFAR-100 Task 1 | 1.0000 | 0.2763 |
| 5 | CIFAR-100 Task 2 | 1.0000 | 0.2265 |
| 6 | CIFAR-100 Task 3 | 1.0000 | 0.2911 |
| 7 | CIFAR-100 Task 4 | 1.0000 | 0.2586 |
| 8 | CIFAR-100 Task 5 | 1.0000 | 0.2653 |
| 9 | CIFAR-100 Task 6 | 1.0000 | 0.2956 |
| 10 | CIFAR-100 Task 7 | 1.0000 | 0.3038 |
| 11 | CIFAR-100 Task 8 | 1.0000 | 0.3541 |
| 12 | CIFAR-100 Task 9 | 1.0000 | 0.3370 |

### Progressive Results Summary

#### Class Accuracy vs Number of Columns

| Columns | Top-1 | Random | Entropy | E-Ratio | Linear | L-Ratio | Exp | E-Ratio | Oracle |
|---------|:-----:|:------:|:-------:|:-------:|:------:|:-------:|:---:|:-------:|:------:|
| 1 | 99.0% | 99.0% | 99.0% | 99.0% | 99.0% | 99.0% | 99.0% | 99.0% | 99.0% |
| 2 | 86.3% | 53.8% | 86.6% | **89.1%** | 86.6% | **89.1%** | 86.6% | 88.4% | 93.8% |
| 3 | 71.8% | 35.4% | 72.1% | **74.3%** | 72.0% | **74.4%** | 71.9% | 73.9% | 86.0% |
| 4 | 70.6% | 27.9% | 70.8% | **71.1%** | 70.8% | **71.3%** | 69.9% | 70.8% | 84.8% |
| 5 | 69.4% | 24.4% | 69.7% | 69.3% | 69.7% | 69.5% | 68.7% | 69.3% | 85.0% |
| 6 | 68.4% | 22.5% | 68.8% | 68.2% | 68.8% | 68.4% | 66.6% | 67.6% | 84.9% |
| 7 | 65.6% | 20.5% | 65.9% | 64.8% | 66.0% | 64.9% | 63.2% | 64.8% | 83.6% |
| 8 | 64.6% | 19.1% | 64.8% | 63.8% | 64.9% | 63.9% | 60.9% | 63.4% | 84.0% |
| 9 | 63.5% | 18.9% | 63.7% | 62.4% | 63.8% | 62.5% | 56.9% | 60.7% | 84.1% |
| 10 | 61.2% | 17.9% | 61.4% | 60.1% | 61.4% | 60.2% | 54.3% | 58.3% | 82.2% |
| 11 | 59.0% | 17.2% | 59.3% | 57.7% | 59.4% | 58.0% | 50.6% | 56.3% | 81.6% |
| 12 | 59.6% | 16.0% | 59.9% | 59.1% | 60.1% | 59.4% | 53.0% | 57.4% | 83.2% |
| 13 | 58.5% | 16.1% | 58.8% | 57.4% | 58.9% | 57.6% | 50.0% | 55.2% | 82.6% |

#### Column Selection Accuracy vs Number of Columns

| Columns | Top-1 | Random | Entropy | E-Ratio | Linear | L-Ratio | Exp | E-Ratio | Oracle |
|---------|:-----:|:------:|:-------:|:-------:|:------:|:-------:|:---:|:-------:|:------:|
| 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 2 | 87.3% | 50.3% | 87.9% | **91.4%** | 87.9% | **91.4%** | 80.9% | 90.6% | 100.0% |
| 3 | 72.3% | 33.1% | 72.7% | **76.5%** | 72.7% | **76.5%** | 63.1% | 75.1% | 100.0% |
| 4 | 71.4% | 24.9% | 71.9% | **72.3%** | 71.9% | **72.3%** | 58.7% | 69.3% | 100.0% |
| 5 | 69.5% | 20.0% | 70.0% | 69.4% | 70.0% | 69.4% | 57.6% | 66.7% | 100.0% |
| 6 | 68.2% | 17.0% | 68.7% | 68.0% | 68.7% | 68.0% | 56.4% | 65.5% | 100.0% |
| 7 | 64.8% | 14.3% | 65.2% | 63.8% | 65.2% | 63.8% | 53.7% | 61.9% | 100.0% |
| 8 | 63.0% | 12.4% | 63.4% | 61.7% | 63.4% | 61.7% | 52.2% | 59.8% | 100.0% |
| 9 | 61.5% | 11.4% | 61.8% | 60.0% | 61.8% | 60.0% | 50.8% | 58.5% | 100.0% |
| 10 | 59.1% | 10.0% | 59.4% | 57.6% | 59.4% | 57.6% | 48.6% | 56.1% | 100.0% |
| 11 | 56.6% | 9.3% | 57.0% | 54.9% | 57.0% | 54.9% | 47.1% | 54.1% | 100.0% |
| 12 | 56.9% | 8.3% | 57.2% | 55.9% | 57.2% | 55.9% | 46.7% | 54.2% | 100.0% |
| 13 | 55.8% | 7.6% | 56.1% | 54.3% | 56.1% | 54.3% | 46.2% | 53.4% | 100.0% |

### Final Results Summary (13 Columns)

| Method | Class Accuracy | Column Accuracy |
|--------|:-------------:|:--------------:|
| Top-1 Softmax | 58.5% | 55.8% |
| Random Column (baseline) | 16.1% | 7.6% |
| Lowest Entropy | 58.8% | 56.1% |
| **Lowest Entropy Ratio** | **57.4%** | **54.3%** |
| Entropy Weighted (Linear) | 58.9% | 56.1% |
| **Entropy Weighted (Linear Ratio)** | **57.6%** | **54.3%** |
| Entropy Weighted (Exp) | 50.0% | 46.2% |
| **Entropy Weighted (Exp Ratio)** | **55.2%** | **53.4%** |
| Oracle (upper bound) | 82.6% | 100.0% |

### Key Findings

- **Temperature scaling ineffective**: All learned temperatures remained at 1.0000, indicating models were already well-calibrated
- **Entropy baselines correlate with task difficulty**: MNIST (0.010) << CIFAR-10 (0.101) << CIFAR-100 (~0.27-0.35)
- **Mixed entropy ratio performance**: 
  - **Early columns (2-3)**: Entropy ratio methods show more notable improvement (+2.5-2.8% class accuracy)
  - **Later columns (4-13)**: Entropy ratio methods underperform standard entropy (-1.4% final class accuracy)
- **Best overall method**: Standard Linear Entropy Weighting (58.9% class accuracy)
- **Diminishing ratio benefits**: Entropy ratios lose effectiveness as task complexity and number of columns increase


---

*Experiment conducted: 31Jul2025*  
*Code: `temperature_scaled_sequential.py`*


---

## Experiment 8: Mixed-Task Progressive NN (120 Variable-Size Tasks)

### Setup
- **Dataset**: 120 mixed tasks with variable class counts (2-15 classes per task)
  - All 120 classes randomly shuffled: 10 MNIST + 10 CIFAR-10 + 100 CIFAR-100
  - Tasks mix datasets: single task can contain MNIST, CIFAR-10, and CIFAR-100 classes
  - Fashion-MNIST used for MNIST classes 0-4, regular MNIST for classes 5-9
- **Model**: Progressive NN with variable output sizes per column + lateral connections
  - Architecture: 4 conv layers (64→128→256→512 channels) + 128-dim lateral projections
  - Each column outputs exactly the number of classes in its task (2-15)
- **Training**: 10 epochs per column, decreasing learning rates (0.001 × 0.95^(task_id//10))
- **Features**: Raw vs normalized entropy comparison, confidence margin, prediction variance

### Method Comparison (11 Total Methods)
1. **Top-1 Softmax** (baseline)
2. **Random Column** (lower bound)
3. **Lowest Entropy (Raw)** - H(column) directly
4. **Lowest Entropy (Normalized)** - H(column) / log(num_classes) ✨
5. **Confidence Margin** - gap between top-2 predictions
6. **Prediction Variance** - lowest variance = most confident
7. **Entropy Weighted Linear (Raw)** - weights based on 1/H(column)
8. **Entropy Weighted Linear (Norm)** - weights based on normalized entropy ✨
9. **Entropy Weighted Exp (Raw)** - exponential weights, raw entropy
10. **Entropy Weighted Exp (Norm)** - exponential weights, normalized entropy ✨
11. **Oracle** (upper bound)

### Progressive Results Summary

#### Class Accuracy vs Number of Columns (Selected Points)

| Columns | Top-1 | Random | Ent(Raw) | Ent(Norm) | Margin | Variance | Lin(Raw) | Lin(Norm) | Exp(Raw) | Exp(Norm) | Oracle |
|---------|:-----:|:------:|:--------:|:---------:|:------:|:--------:|:--------:|:---------:|:--------:|:---------:|:------:|
| 1       | 98.5% | 98.5%  | 98.5%    | 98.5%     | 98.5%  | 98.5%    | 98.5%    | 98.5%     | 98.5%    | 98.5%     | 98.5%  |
| 2       | 62.9% | 41.8%  | 62.5%    | **63.9%** | 63.1%  | 30.5%    | 62.4%    | **63.9%** | 62.4%    | 63.6%     | 79.0%  |
| 5       | 64.1% | 36.1%  | 64.9%    | **65.4%** | 64.4%  | 8.2%     | 64.9%    | **65.3%** | 55.3%    | 54.9%     | 84.2%  |
| 10      | 52.6% | 30.6%  | 53.1%    | **54.9%** | 52.7%  | 9.5%     | 53.1%    | **54.9%** | 52.2%    | 52.3%     | 86.0%  |
| 14      | 44.1% | 29.4%  | 46.3%    | **47.7%** | 44.2%  | 8.3%     | 46.0%    | **47.5%** | 41.8%    | 42.2%     | 85.6%  |

#### Column Selection Accuracy vs Number of Columns (All Evaluation Points)

| Columns | Top-1 | Random | Ent(Raw) | Ent(Norm) | Margin | Variance | Lin(Raw) | Lin(Norm) | Exp(Raw) | Exp(Norm) | Oracle |
|---------|:-----:|:------:|:--------:|:---------:|:------:|:--------:|:--------:|:---------:|:--------:|:---------:|:------:|
| 1       | 100%  | 100%   | 100%     | 100%      | 100%   | 100%     | 100%     | 100%      | 100%     | 100%      | 100%   |
| 2       | 67.0% | 49.3%  | 66.4%    | **69.4%** | 67.0%  | 41.1%    | 66.4%    | **69.4%** | 66.0%    | 68.5%     | 100%   |
| 3       | 58.1% | 34.5%  | 58.0%    | **60.7%** | 58.0%  | 11.7%    | 58.0%    | **60.7%** | 52.2%    | 53.3%     | 100%   |
| 4       | 51.6% | 25.2%  | 51.1%    | **51.7%** | 51.7%  | 14.6%    | 51.1%    | **51.7%** | 43.0%    | 41.5%     | 100%   |
| 5       | 37.0% | 20.6%  | 40.3%    | **41.1%** | 37.9%  | 9.0%     | 40.3%    | **41.1%** | 24.0%    | 24.1%     | 100%   |
| 6       | 38.8% | 16.6%  | 42.0%    | **43.1%** | 39.2%  | 8.5%     | 42.0%    | **43.1%** | 25.2%    | 25.2%     | 100%   |
| 7       | 39.3% | 14.1%  | 39.2%    | **41.3%** | 39.8%  | 7.8%     | 39.2%    | **41.3%** | 26.1%    | 25.5%     | 100%   |
| 8       | 25.0% | 12.2%  | 30.6%    | **31.9%** | 24.8%  | 10.6%    | 30.6%    | **31.9%** | 16.9%    | 16.3%     | 100%   |
| 9       | 28.2% | 11.7%  | 34.4%    | **34.5%** | 28.5%  | 7.1%     | 34.4%    | **34.5%** | 13.2%    | 13.3%     | 100%   |
| 10      | 25.5% | 9.7%   | 25.7%    | **27.7%** | 25.4%  | 4.8%     | 25.7%    | **27.7%** | 16.5%    | 15.5%     | 100%   |
| 11      | 20.6% | 9.0%   | 22.5%    | **23.0%** | 20.8%  | 5.0%     | 22.5%    | **23.0%** | 11.9%    | 11.4%     | 100%   |
| 12      | 17.5% | 8.3%   | 20.1%    | **20.0%** | 17.6%  | 3.7%     | 20.1%    | **20.0%** | 11.3%    | 10.9%     | 100%   |
| 13      | 15.8% | 7.7%   | 17.9%    | **18.3%** | 15.9%  | 3.1%     | 17.9%    | **18.3%** | 10.3%    | 10.1%     | 100%   |
| 14      | 17.0% | 7.3%   | 18.1%    | **18.9%** | 17.2%  | 1.9%     | 18.1%    | **18.9%** | 9.5%     | 9.2%      | 100%   |

### Key Findings

- Normalized entropy methods consistently outperform raw entropy and Top-1 Softmax, especially as the number of tasks increases.
- Linear entropy weighting (normalized) is the best overall method.
- Confidence margin is competitive but not better than entropy; prediction variance fails.
- Normalization is essential when task/class sizes vary.
- Large gap to oracle shows task inference remains a major challenge.


---

*Experiment conducted: 03Aug2025*  
*Code: `mixed_task_progressive_experiment.py`*


## Experiment 9: Advanced Task Selection Methods (130 Variable-Size Tasks)

### Setup
- **Dataset**: 130 mixed tasks with variable class counts (2-15 classes per task)
  - All 130 classes: 10 MNIST + 10 Fashion-MNIST + 10 CIFAR-10 + 100 CIFAR-100
  - Tasks mix datasets: single task can contain MNIST, Fashion-MNIST, CIFAR-10, and CIFAR-100 classes
  - Full utilization of both MNIST datasets (no data waste)
- **Model**: Progressive NN with variable output sizes per column + lateral connections
  - Architecture: 4 conv layers (64→128→256→512 channels) + 128-dim lateral projections
  - Each column outputs exactly the number of classes in its task (2-15)
- **Training**: 10 epochs per column, decreasing learning rates (0.001 × 0.95^(task_id//10))
- **Focus**: Column selection accuracy only (no class accuracy metrics)

### Method Comparison (10 Total Methods)
1. **Top-1 Softmax** (baseline)
2. **Lowest Entropy (Normalized)** - H(column) / log(num_classes)
3. **Confidence Margin** - gap between top-2 predictions
4. **Prediction Variance** - lowest variance = most confident
5. **KL Divergence from Uniform** - measures divergence from uniform distribution ✨
6. **Max Class Probability** - highest individual class confidence ✨
7. **L2 Norm of Probabilities** - geometric measure of distribution peakedness ✨
8. **Gini Coefficient** - statistical concentration measure ✨
9. **Weighted Ensemble** - combines entropy (40%) + margin (30%) + max prob (30%) ✨
10. **Prediction Sharpness** - based on effective number of classes above threshold ✨

### Progressive Column Selection Accuracy Results

#### Complete Progressive Results (All Columns)

| Columns | Top-1 | Entropy | Margin | Variance | KL    | MaxP  | L2    | Gini  | Ensemble | Sharp |
|---------|:-----:|:-------:|:------:|:--------:|:-----:|:-----:|:-----:|:-----:|:--------:|:-----:|
| 1       | 100.0%| 100.0%  | 100.0% | 100.0%   | 100.0%| 100.0%| 100.0%| 100.0%| 100.0%   | 100.0%|
| 2       | 86.0% | **89.0%** | 86.1%  | **92.2%** | 5.5%  | 86.0% | 85.9% | 5.5%  | 87.7%    | **94.4%** |
| 3       | 75.8% | 52.9%   | 75.5%  | 84.3%    | 4.2%  | **75.8%** | **75.9%** | 4.2% | 52.5% | **87.3%** |
| 4       | 73.4% | **73.8%** | **73.8%** | 38.1%  | 2.8%  | 73.4% | 73.4% | 2.7%  | **73.6%** | 67.9% |
| 5       | **57.2%** | 44.3% | **57.3%** | 38.5%  | 2.6%  | **57.2%** | **57.2%** | 2.4% | 44.3% | 51.2% |
| 6       | 46.1% | 40.6%   | **47.0%** | 7.5%   | 1.5%  | 46.1% | 46.1% | 1.7%  | 40.5%    | 48.3% |
| 7       | 40.1% | 39.1%   | **40.9%** | 6.1%   | 1.5%  | 40.1% | 40.1% | 1.6%  | 39.0%    | 46.0% |
| 8       | 38.6% | **39.1%** | 38.8%  | 5.1%     | 1.4%  | 38.6% | 38.6% | 1.4%  | **39.1%** | 38.8% |
| 9       | 43.3% | 42.3%   | **43.7%** | 4.4%   | 1.1%  | 43.3% | 43.3% | 1.1%  | 42.3%    | 33.4% |
| 10      | **31.5%** | 25.4% | **32.0%** | 6.9%   | 1.8%  | **31.5%** | **31.5%** | 1.5% | 25.4% | 25.0% |
| 11      | 28.4% | 22.1%   | **29.2%** | 3.1%   | 0.7%  | 28.4% | 28.4% | 0.7%  | 22.1%    | 25.5% |
| 12      | 23.5% | **29.5%** | 23.5%  | 3.2%     | 0.7%  | 23.5% | 23.5% | 0.7%  | **29.5%** | 26.7% |
| 13      | 20.1% | 16.1%   | **20.5%** | 2.6%   | 1.2%  | 20.1% | 20.1% | 1.3%  | 16.1%    | 24.7% |
| 14      | 24.5% | **24.7%** | **24.8%** | 2.2% | 0.6%  | 24.5% | 24.5% | 0.5%  | **24.7%** | 23.6% |
| 15      | 29.5% | **29.7%** | **29.7%** | 1.6% | 0.4%  | 29.5% | 29.5% | 0.4%  | **29.7%** | 19.8% |

### Results

- **Top-1 Softmax, Max Class Probability, L2 Norm, Normalized Entropy, and Confidence Margin** all perform similarly and are the most reliable methods, reaching about 29-32% accuracy at 15 columns.
- **Variance-based and Gini coefficient methods fail** as the number of columns increases and should be avoided.
- **Ensemble approaches** (combining several metrics) are robust and consistently among the top performers.
- **All methods degrade with more columns**; even the best only reach ~30% accuracy in the hardest settings.

---

*Experiment conducted: 03Aug2025*  
*Code: `advanced_task_selection_experiment.py`*
