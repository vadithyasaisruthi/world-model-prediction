import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import joblib

def dataset(n, seed):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n):
        p = rng.integers(0, 6, 2)
        walls = rng.random((6, 6)) < .2
        walls[tuple(p)] = False
        a = int(rng.integers(4))
        q = p + np.array([[0,1],[1,0],[0,-1],[-1,0]])[a]
        moved = bool(np.all((q >= 0) & (q < 6)) and not walls[tuple(q)])
        # Local obstacle observations in each of four directions.
        blocked = []
        for d in [[0,1],[1,0],[0,-1],[-1,0]]:
            t = p + d
            blocked.append(int(not np.all((t >= 0) & (t < 6)) or walls[tuple(t)]))
        X.append([*blocked, *np.eye(4)[a]])
        y.append(int(moved))
    return np.array(X), np.array(y)

if __name__ == '__main__':
    X,y = dataset(4000,42)
    Xt,yt = dataset(1000,43)
    model = MLPClassifier(hidden_layer_sizes=(32,16), random_state=42, max_iter=300)
    model.fit(X,y)
    pred = model.predict(Xt)
    print(f'Always-move baseline: {accuracy_score(yt,np.ones_like(yt)):.2%}')
    print(f'Next-position prediction accuracy: {accuracy_score(yt,pred):.2%}')
    joblib.dump(model,'model.joblib')
