from enum import Enum
import arabic_reshaper
import torch
import torch.nn as nn
from torch.nn import functional as F
torch.manual_seed(1200)
from bidi.algorithm import get_display
from tokenizer import CharTokenizer


max_iters = 5000
eval_intervals = 500
learning_rate = 3e-4
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device: ", device)
eval_iters = 200
n_embd = 384

with open("arabic.txt", 'r', encoding='utf-8') as f:
    text = f.read()

print("length of chars of dataset", len(text))
print(get_display(arabic_reshaper.reshape((text[:1000]))))

tokenizer = CharTokenizer(text)
vocab = tokenizer.vocab
vocabSize = tokenizer.vocab_size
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

sequenceLength = 256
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

batchSize = 64
class Split(Enum):
    TRAIN = "train"
    VALIDATE = "validate"
    
def get_batch(split: Split):
    data = trainData if split == Split.TRAIN else validateData
    startIndexes = torch.randint(len(data) - sequenceLength, (batchSize,))
    x = torch.stack([data[i:i+sequenceLength] for i in startIndexes])
    y = torch.stack([data[i+1:i+sequenceLength+1] for i in startIndexes])
    x, y = x.to(device), y.to(device)
    return x, y

torch.no_grad()
def estimate_loss():
    out = {}
    m.eval()
    for split in (Split.TRAIN, Split.VALIDATE):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split)
            logits, loss = m(xb, yb)
            losses[k] = loss.item()
        out[split.value] = losses.mean()
    m.train()
    return out


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(sequenceLength, sequenceLength)))
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(0.2)
    def forward(self, x):
        return self.dropout(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))
    
class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, n_embd*4),
            nn.ReLU(),
            nn.Linear(n_embd*4, n_embd),
            nn.Dropout(0.2),
        )
        
    def forward(self, x):
        return self.net(x)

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

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffw = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffw(self.ln2(x))
        return x
    
class NeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocabSize, n_embd)
        self.position_embedding_table = nn.Embedding(sequenceLength, n_embd)
        # TODO: make this a hyper parameter later 
        self.blocks = nn.Sequential(
            Block(n_embd, 6),
            Block(n_embd, 6),   
            Block(n_embd, 6),
            Block(n_embd, 6),
            Block(n_embd, 6),
            Block(n_embd, 6),
        )
        self.ln_f  = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocabSize)
        
    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if targets is None:
            loss = None
        else:  
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for i in range(max_new_tokens):
            logits, loss = self(idx[:, -sequenceLength:])
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=1)
            idx_next = torch.multinomial(probs, num_samples=1)
            #idx_next = torch.argmax(probs, dim=1, keepdim=True)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

m = NeuralNetwork()
m = m.to(device)
totalParams = sum(p.numel() for p in m.parameters())
print()
logits, loss = m(xb, yb)
print(logits.shape)
print(loss)
idx = torch.zeros((1, 1), dtype=torch.long, device=device)
print(get_display(arabic_reshaper.reshape(decode(m.generate(idx, max_new_tokens=100)[0].tolist()))))

optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)
for step in range(max_iters):
    if step % eval_intervals == 0:
        losses = estimate_loss()
        print(f"step {step}: train loss {losses['train']}, validate loss {losses['validate']}")

    xb, yb = get_batch(Split.TRAIN)
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

def print_token_probs(model, vocab, from_token, to_token=None, topk=10):
    from_idx = vocab.index(from_token)
    logits = model.token_embedding_table.weight[from_idx]
    probs = F.softmax(logits, dim=0)
    print(f"\nSoftmax probabilities for token {repr(from_token)} (index {from_idx}):")
    top_indices = torch.topk(probs, topk).indices.tolist()
    for idx in top_indices:
        char = inttostr[idx]
        prob = probs[idx].item()
        print(f"Token: {repr(char)} (index {idx}), Probability: {prob:.4f}")
    if to_token is not None:
        to_idx = vocab.index(to_token)
        print(f"\nProbability of transitioning from {repr(from_token)} to {repr(to_token)}: {probs[to_idx].item():.4f}")
    print("\nFull logits:", logits)

print(get_display(arabic_reshaper.reshape(decode(m.generate(idx, max_new_tokens=400)[0].tolist()))))
#print_token_probs(m, vocab, '\n', ' ')

B, T, C = 4, 8, 2
x = torch.randn(B, T, C)
x.shape

xbow = torch.zeros((B, T, C))
for b in range(B):
    for t in range(T):
        xprev = x[b, :t+1] 
        xbow[b, t] = torch.mean(xprev, dim=0)

print(x)
print(xbow)

wei = torch.tril(torch.ones(T, T))
wei = wei / wei.sum(1, keepdim=True)
print(wei)
print(x)
xbow2 = wei @ x
print(xbow2)
print(torch.allclose(xbow, xbow2))

tril = torch.tril(torch.ones(T, T))
wei = torch.zeros((T, T))
wei = wei.masked_fill(tril == 0, float('-inf'))
wei = F.softmax(wei, dim=1) 
xbow3 = wei @ x
print(torch.allclose(xbow, xbow3))

B,T,C = 4,8,32
x = torch.randn(B,T,C)
head_size = 16
value = nn.Linear(C, head_size, bias=False)
key = nn.Linear(C, head_size, bias=False)
query = nn.Linear(C, head_size, bias=False)
k = key(x)
q = query(x)
wei = q @ k.transpose(-2, -1) 

tril = torch.tril(torch.ones(T, T))
#wei = torch.zeros((T, T))
wei = wei.masked_fill(tril == 0, float('-inf'))
wei = F.softmax(wei, dim=1) 
v = value(x)
out = wei @ v
print(out.shape)

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Model size: {total * 4 / 1024 / 1024:.2f} MB (float32)")
    
    return total

total_params = count_parameters(m)
print(f"Total parameters in the model: {total_params}")