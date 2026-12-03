import torch.nn as nn

class MulticlassClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 3) # this layer (single neuron) has 3 outputs because the model will produces 3 logits corresponding to the 3 classes (small number, medium number, large number)
    
    def forward(self, x):
        return self.linear(x)