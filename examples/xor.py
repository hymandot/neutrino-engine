import numpy as np

from neutrino import Tensor, manual_seed, nn, optim
from neutrino.data import ArrayDataset, DataLoader
from neutrino.training import Trainer


def main() -> None:
    manual_seed(42)
    features = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=np.float32)
    labels = np.array([0, 1, 1, 0])
    loader = DataLoader(ArrayDataset(features, labels), batch_size=4, shuffle=True, seed=42)
    model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
    history = Trainer(model, optim.Adam(model.parameters(), lr=0.05)).fit(loader, epochs=100)
    print(history[-1]["train"])
    print(model(Tensor(features)).data.argmax(axis=-1))


if __name__ == "__main__":
    main()
