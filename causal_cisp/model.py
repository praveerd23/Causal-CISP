class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.fc1(x)))
        out = self.bn2(self.fc2(out))
        return F.relu(out + identity)


class ResMLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()

        self.input_layer = nn.Linear(input_dim, 256)
        self.res1 = ResidualBlock(256)
        self.res2 = ResidualBlock(256)
        self.embedding = nn.Linear(256, 128)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.input_layer(x))
        x = self.res1(x)
        x = self.res2(x)
        z = F.relu(self.embedding(x))
        out = self.classifier(z)
        return z, out

