# World Model-Based Future State Prediction

## Overview

This project implements an action-conditioned world model that predicts the future state of an agent in a simulated grid-world environment. The model learns the relationship between current observations, actions and subsequent states using a neural network.

The main objective is to understand how intelligent agents can learn environmental dynamics and predict the consequences of their actions before executing them.

## Objectives

- Learn environmental dynamics from simulated interactions.
- Predict future states based on current observations and actions.
- Understand action-conditioned predictive learning.
- Compare neural network predictions with a simple movement baseline.
- Explore the fundamentals of world models for intelligent decision-making.

## Technologies Used

- Python
- PyTorch
- NumPy
- Neural Networks
- Grid-World Simulation
- Supervised Learning

## Model Architecture

```text
Current State + Environmental Observation
                   |
             Input Action
                   |
           Feature Representation
                   |
              Neural Network
                   |
          Predicted Future State
                   |
         Performance Evaluation
```

The neural network receives information about the current state, surrounding environment and intended action. It learns to predict the resulting state by training on simulated state transitions.

## Methodology

### 1. Environment Simulation

A grid-world environment is used to simulate agent movement and obstacle interactions. The agent can move in different directions depending on its selected action.

### 2. Dataset Generation

Training samples are generated through simulated interactions with the environment. Each sample contains information about the current state, action and resulting future state.

### 3. Model Training

A neural network is trained using supervised learning to approximate the transition dynamics of the environment.

### 4. Future State Prediction

The trained model predicts the resulting state for a given observation and action.

For example, when an obstacle blocks the intended movement, the model should predict that the agent remains in its current position.

### 5. Performance Evaluation

The model is evaluated on independently generated test samples and compared with an always-move baseline that assumes movement is successful.

## Experimental Results

The initial prototype was evaluated using synthetic grid-world data.

| Parameter | Value |
|---|---:|
| Training Samples | 4,000 |
| Testing Samples | 1,000 |
| Total Samples | 5,000 |
| Baseline Accuracy | 67.90% |
| World Model Accuracy | 100.00% |
| Accuracy Improvement | 32.10 percentage points |

## Results and Discussion

The neural network demonstrated the ability to learn basic environmental transition rules, including movement restrictions caused by obstacles.

The always-move baseline achieved an accuracy of 67.90%, while the neural network achieved 100% accuracy in the initial simulated experiment.

The high prediction accuracy is attributed to the simple and deterministic nature of the simulated environment. These results should not be interpreted as evidence of equivalent performance in complex or real-world environments.

## Applications

- Predictive learning
- Model-based reinforcement learning
- Autonomous navigation
- Intelligent decision-making
- Action planning
- Robotics simulation

## Project Structure

```text
world-model-prediction/
├── main.py
├── requirements.txt
├── results.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Installation and Execution

Clone the repository:

```bash
git clone https://github.com/vadithyasaisruthi/world-model-prediction.git
cd world-model-prediction
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the implementation:

```bash
python main.py
```

## Limitations

- The environment is simulated and deterministic.
- The training dataset is synthetically generated.
- The model focuses on basic state-transition prediction.
- Complex visual observations and real-world sensor noise are not considered.
- Long-horizon prediction and physical robot deployment have not been evaluated.

## Future Improvements

- Introduce dynamic obstacles and stochastic environments.
- Extend the model to multi-step future state prediction.
- Incorporate image-based observations using CNN encoders.
- Explore latent-space representations.
- Integrate model-based reinforcement learning.
- Investigate transformer-based predictive architectures.
- Extend the framework towards vision-language-action learning.

## Conclusion

This project demonstrates a fundamental approach to action-conditioned world modeling through supervised learning. It provides a starting point for understanding how intelligent agents can learn environmental dynamics and use future state predictions for planning and decision-making.

## License

This project is licensed under the MIT License.
