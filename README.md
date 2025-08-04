# Entropy-Based Column Selection in Progressive Neural Networks

**TL;DR:** Tested whether entropy can help select the right column in Progressive Neural Networks when task identity is unknown. Found marginal improvements (0.4-0.6%) that don't scale well. The fundamental task inference problem remains largely unsolved.

## The Idea

Progressive Neural Networks (PNNs) freeze previous task columns and add new ones for each task, preventing catastrophic forgetting. But at inference time, how do you know which column to use without knowing the task?

**Hypothesis:** The column with lowest output entropy should be most confident and therefore correct.

## What We Tested

- **Datasets:** MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100
- **Scale:** 2 tasks → 130 mixed tasks  
- **Methods:** Various entropy-based selection vs. Top-1 Softmax baseline. 

## Results
The most promising low/no computation approach is to choose the column (task) based on normalized entropy ($H(\text{col})/log(len(\text{col}))$). This normalization allows for comparing entropy based confidence across differing task sizes. 

See the experiment_results.md file for more detailed notes on the experiments that were run and their results. 


## Conclusion

Entropy based methods *can* improve task selection compared to methods like Top-1 Softmax, but only marginally. Task selection in PNN remains largely unsolved with low computational approaches. 

## Files

- `experiment_results.md` - Detailed results from all 9 experiments
- `*_experiment.py` - Experimental code for different setups
- `statistical_results_*.json` - Statistical validation data
