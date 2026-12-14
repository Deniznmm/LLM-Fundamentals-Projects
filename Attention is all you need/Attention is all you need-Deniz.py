#Paper: "Vaswani A, Shazeer N, Parmar N, Uszkoreit J, Jones L, Gomez AN, Kaiser Ł, Polosukhin I.
# Attention is all you need.
# Advances in neural information processing systems. 2017;30."
#Denizmohammadzadeh
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. Attention
def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):

    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        attn = dropout(attn)
    return attn @ v, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, n_heads=8, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.attn = None  # برای visualization

    def forward(self, query, key, value, mask=None):
        B = query.size(0)

        # (B, L, d_model) -> (B, h, L, d_k)
        def split(x, w):
            return w(x).view(B, -1, self.h, self.d_k).transpose(1, 2)

        q, k, v = split(query, self.w_q), split(key, self.w_k), split(value, self.w_v)

        out, self.attn = scaled_dot_product_attention(q, k, v, mask, self.dropout)

        # (B, h, L, d_k) -> (B, L, d_model)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.h * self.d_k)
        return self.w_o(out)

# 2. Feed Forward
class PositionwiseFeedForward(nn.Module):

    def __init__(self, d_model=512, d_ff=2048, dropout=0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.dropout(F.relu(self.w1(x))))

# 3. Embedding + Positional Encoding
class PositionalEncoding(nn.Module):
    """
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.scale = math.sqrt(d_model)

    def forward(self, x):
        return self.emb(x) * self.scale

# 4. Encoder / Decoder Layers  (Post-LN)
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, src_mask)))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, tgt_mask)))
        x = self.norm2(x + self.dropout(self.cross_attn(x, memory, memory, src_mask)))
        x = self.norm3(x + self.dropout(self.ffn(x)))
        return x

# 5. Encoder / Decoder
class Encoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


class Decoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x

# 6. Transformer
class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab,
        tgt_vocab,
        d_model=512,
        n_heads=8,
        n_layers=6,
        d_ff=2048,
        dropout=0.1,
        max_len=5000,
        pad_idx=0,
        share_embeddings=False,
    ):
        super().__init__()
        self.pad_idx = pad_idx

        self.src_embed = nn.Sequential(
            TokenEmbedding(src_vocab, d_model), PositionalEncoding(d_model, dropout, max_len)
        )
        self.tgt_embed = nn.Sequential(
            TokenEmbedding(tgt_vocab, d_model), PositionalEncoding(d_model, dropout, max_len)
        )
        self.encoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.decoder = Decoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.generator = nn.Linear(d_model, tgt_vocab)

    
        if share_embeddings:
            assert src_vocab == tgt_vocab
            self.src_embed[0].emb.weight = self.tgt_embed[0].emb.weight
            self.generator.weight = self.tgt_embed[0].emb.weight

        self._init_parameters()

    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    #Masks
    def make_src_mask(self, src):
        return (src != self.pad_idx).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt):
        # padding mask  (B, 1, 1, T)  &  causal mask (1, 1, T, T)
        T = tgt.size(1)
        pad_mask = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=tgt.device))
        return pad_mask & causal.unsqueeze(0).unsqueeze(0)

    # forward
    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, tgt, memory, src_mask, tgt_mask):
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)

    def forward(self, src, tgt):
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt)
        memory = self.encode(src, src_mask)
        out = self.decode(tgt, memory, src_mask, tgt_mask)
        return self.generator(out)  # (B, T, tgt_vocab)

    @torch.no_grad()
    def greedy_decode(self, src, bos_idx, eos_idx, max_len=50):
        self.eval()
        src_mask = self.make_src_mask(src)
        memory = self.encode(src, src_mask)
        ys = torch.full((src.size(0), 1), bos_idx, dtype=torch.long, device=src.device)

        for _ in range(max_len - 1):
            tgt_mask = self.make_tgt_mask(ys)
            out = self.decode(ys, memory, src_mask, tgt_mask)
            next_tok = self.generator(out[:, -1]).argmax(-1, keepdim=True)
            ys = torch.cat([ys, next_tok], dim=1)
            if (next_tok == eos_idx).all():
                break
        return ys

# 7. Noam Scheduler  (Paper formula:3)
# lrate = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)
def noam_optimizer(model, d_model, warmup=4000, factor=1.0):
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)

    def lr_lambda(step):
        step = max(step, 1)
        return factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return opt, sched


PAD, BOS, EOS = 0, 1, 2


def make_copy_batch(batch_size, seq_len, vocab, device):
    data = torch.randint(3, vocab, (batch_size, seq_len), device=device)
    bos = torch.full((batch_size, 1), BOS, device=device)
    eos = torch.full((batch_size, 1), EOS, device=device)
    src = data
    tgt_in = torch.cat([bos, data], dim=1) 
    tgt_out = torch.cat([data, eos], dim=1)
    return src, tgt_in, tgt_out


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab, seq_len = 20, 10
    d_model = 128

    model = Transformer(
        vocab, vocab, d_model=d_model, n_heads=4, n_layers=2, d_ff=512,
        dropout=0.1, pad_idx=PAD,
    ).to(device)
    print(f"Parameters:{sum(p.numel() for p in model.parameters()):,}")

    optimizer, scheduler = noam_optimizer(model, d_model, warmup=400)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)

    for step in range(1, 1501):
        model.train()
        src, tgt_in, tgt_out = make_copy_batch(64, seq_len, vocab, device)
        logits = model(src, tgt_in)
        loss = criterion(logits.reshape(-1, vocab), tgt_out.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % 100 == 0:
            print(f"step {step:4d} | loss {loss.item():.4f}")

    #Evaluation
    src, _, tgt_out = make_copy_batch(5, seq_len, vocab, device)
    pred = model.greedy_decode(src, BOS, EOS, max_len=seq_len + 2)[:, 1:]
    for s, p in zip(src, pred):
        print("src :", s.tolist())
        print("pred:", p.tolist())
        print()


if __name__ == "__main__":
    main()
