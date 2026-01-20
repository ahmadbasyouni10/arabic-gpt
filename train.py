from enum import Enum
import arabic_reshaper
import torch
import torch.nn as nn
from torch.nn import functional as F
torch.manual_seed(1200)

from bidi.algorithm import get_display

with open("arabic.txt", 'r', encoding='utf-8') as f:
    text = f.read()

print("length of chars of dataset", len(text))
print(get_display(arabic_reshaper.reshape((text[:1000]))))

vocab = sorted(list(set(text)))
vocabSize = len(vocab)
print("Vocab Size: ", vocabSize)
print("Vocab: ", vocab)

strtoint = {c:i for i, c in enumerate(vocab)}
inttostr = {i:c for i, c in enumerate(vocab)}
encode = lambda s: [strtoint[c] for c in s]
decode = lambda l: "".join(inttostr[i] for i in l)

data = torch.tensor(encode(text), dtype=torch.long)
print(data.shape, data.dtype)
print("Space token embedding is: ", vocab.index(" "))
print(data[:1000])

n = int(0.9*len(data))
trainData = data[:n]
validateData = data[n:]

sequenceLength = 8
firstSequence = trainData[:sequenceLength+1]
print(f"First sequence: {firstSequence}")
firstSequenceDecoded = get_display(arabic_reshaper.reshape(decode(firstSequence.tolist())))
print(f"First sequence before tokenized: {firstSequenceDecoded}")
x = trainData[:sequenceLength+1]
y = trainData[1:sequenceLength+1]
for i in range(1, sequenceLength+1):
    context = x[:i]
    contextDecoded = get_display(arabic_reshaper.reshape(decode(context.tolist())))
    target = x[i]
    targetDecoded = get_display(arabic_reshaper.reshape(decode([target.item()])))
    print(f"example #{i} for model to learn from one sequence of sequence length = {sequenceLength}, input={context, contextDecoded}, target={target, targetDecoded}")

batchSize = 4
class Split(Enum):
    TRAIN = "train"
    VALIDATE = "validate"
    
def get_batch(split: Split):
    data = trainData if split == Split.TRAIN else validateData
    startIndexes = torch.randint(len(data) - sequenceLength, (batchSize,))
    x = torch.stack([data[i:i+sequenceLength] for i in startIndexes])
    y = torch.stack([data[i+1:i+sequenceLength+1] for i in startIndexes])
    return x, y

xb, yb = get_batch("train")
print(f"inputs: {xb.shape}")
print(xb)
print(f"targets: {yb.shape}")
print(yb)

print(f"One batch of size {batchSize}")
for sequence in range(batchSize):
    print(f"Sequence #{sequence+1}")
    for t in range(sequenceLength):
        context = xb[sequence, :t+1]
        target = yb[sequence, t]
        print(f"When input is {context.tolist()} the target: {target}")

class NeuralNetwork(nn.Module):

    def __init__(self, vocabSize):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocabSize, vocabSize)
        
    def forward(self, idx, targets):
        logits = self.token_embedding_table(idx)
        B, T, C = logits.shape
        logits = logits.view(B*T, C)
        targets = targets.view(B*T)
        loss = F.cross_entropy(logits, targets)
        return logits, loss

m = NeuralNetwork(vocabSize)
logits, loss = m(xb, yb)
print(logits.shape)
print(loss)