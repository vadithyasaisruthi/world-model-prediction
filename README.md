# Action-Conditioned World Model

A small educational grid-world dynamics prototype. A neural network predicts whether a robot moves or remains stationary given four local obstacle observations and a one-hot action. The next position is obtained by applying the predicted movement to the current position.

## Run

```bash
pip install -r requirements.txt
python main.py
```

## Experiment

Synthetic 6x6 environments, 4,000 training transitions and 1,000 independently seeded test transitions. Compare the MLP with an always-move baseline. Accuracy measures exact one-step position prediction because the action determines the displacement.

## Limitations

This is a local, deterministic, one-step dynamics learning exercise, not a video prediction model or a full robotic world model. No physical robot or external dataset is used. Multi-step rollouts and visual encoders are future extensions.
