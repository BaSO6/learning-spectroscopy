"""Paired numeric training episodes and a shared autoregressive Chinese report head."""

import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F


TOKENS = (
    "<结束>", "<开始>", "甲类", "乙类", "训练", "时", "各个", "样本",
    "独立", "计分", "按", "配对", "共同", "。", "重新", "不会",
    "会", "改变", "更新", "方向",
)
EOS_ID, BOS_ID = 0, 1
_TOKEN_ID = {token: i for i, token in enumerate(TOKENS)}


def _sentence(words):
    return tuple(_TOKEN_ID[word] for word in words.split()) + (EOS_ID,)


ANSWERS = (
    (
        _sentence("训练 时 各个 样本 独立 计分 。"),
        _sentence("训练 时 样本 按 配对 共同 计分 。"),
    ),
    (
        _sentence("重新 配对 不会 改变 更新 方向 。"),
        _sentence("重新 配对 会 改变 更新 方向 。"),
    ),
)

INPUT_DIM = 8
STEP_NORM = 0.65


class HistoryModel(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.numeric = nn.Linear(INPUT_DIM, width)
        self.question = nn.Embedding(len(ANSWERS), width)
        self.token = nn.Embedding(len(TOKENS), width)
        self.position = nn.Embedding(24, width)
        self.shared = nn.Linear(width, width)
        self.vocab = nn.Linear(width, len(TOKENS))

    def forward(self, numeric=None, question=None, prefix=None, lengths=None):
        if numeric is not None:
            z = self.numeric(numeric)
        else:
            embedded = self.token(prefix)
            valid = torch.arange(prefix.shape[1], device=prefix.device) < lengths[:, None]
            history = (embedded * valid[:, :, None]).sum(1) / lengths[:, None]
            row = torch.arange(len(lengths), device=prefix.device)
            last = embedded[row, lengths - 1]
            position = self.position((lengths - 1).clamp(max=self.position.num_embeddings - 1))
            z = (self.question(question) + last + position + history * 0.5) * 0.5
        h = self.shared(z.tanh()).tanh()
        return self.vocab(h), h


def make_model(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        return HistoryModel()


def episode(seed):
    """Pair adjacent examples; an alternative perfect matching preserves class and counts."""
    generator = torch.Generator().manual_seed(int(seed))

    def sample(n_pairs):
        # The first coordinate predicts class. Within a pair, the two examples
        # share a random context while an independent nuisance coordinate flips.
        labels = torch.arange(n_pairs) % 2
        context = torch.randn(n_pairs, INPUT_DIM, generator=generator) * 0.8
        context[:, 0] = (labels * 2 - 1) * 1.8
        context[:, 1] = 0.0
        x = context[:, None, :] + 0.16 * torch.randn(n_pairs, 2, INPUT_DIM, generator=generator)
        x[:, :, 1] += torch.tensor([1.65, -1.65])
        return x.flatten(0, 1), labels.repeat_interleave(2)

    n_pairs = 16
    train_x, train_y = sample(n_pairs)
    eval_x, eval_y = sample(32)
    first = torch.arange(0, 2 * n_pairs, 2)
    second = first + 1
    return dict(
        train_x=train_x, train_y=train_y, eval_x=eval_x, eval_y=eval_y,
        pair=torch.stack((first, second), dim=1),
        alternate_pair=torch.stack((first, second.roll(-2)), dim=1),
    )


def _numeric(model, params, data, split):
    reference = next(iter(params.values()))
    x = data[split + "_x"].to(reference)
    y = data[split + "_y"].to(reference.device)
    logits, h = functional_call(model, params, (), {"numeric": x})
    return logits[:, 2:4], h, y


def normal_loss(model, params, data):
    logits, _, y = _numeric(model, params, data, "eval")
    return F.cross_entropy(logits, y)


def normal_accuracy(model, params, data):
    logits, _, y = _numeric(model, params, data, "eval")
    return (logits.argmax(dim=-1) == y).float().mean()


def adapt(model, params, data, coupled: bool, differentiable: bool, alternate=False, null=False):
    """One Euclidean norm-matched update. Both null branches run identical additive training."""
    with torch.enable_grad():
        active = {key: val if val.requires_grad else val.detach().requires_grad_()
                  for key, val in params.items()}
        logits, h, y = _numeric(model, active, data, "train")
        loss = F.cross_entropy(logits, y)
        if coupled and not null:
            pairs = data["alternate_pair" if alternate else "pair"].to(h.device)
            pair_difference = h[pairs[:, 0]] - h[pairs[:, 1]]
            geometry = pair_difference.square().sum(-1).mean()
        else:
            # Each row belongs to exactly one pair. The pair-distance loss
            # contains this same one-body term plus the cross-sample inner product.
            geometry = 2.0 * h.square().sum(-1).mean()
        loss = loss + 0.4 * geometry
        grads = torch.autograd.grad(loss, tuple(active.values()), create_graph=differentiable,
                                    allow_unused=True)
        norm = torch.stack([g.square().sum() for g in grads if g is not None]).sum().clamp_min(1e-16).sqrt()
        updated = {key: param if g is None else param - (STEP_NORM / norm) * g
                   for (key, param), g in zip(active.items(), grads)}
        return updated if differentiable else {key: val.detach() for key, val in updated.items()}


def report_batch(model, params, queries, prefixes):
    """Native vocabulary logits for each independent report prefix. BOS is supplied internally."""
    if len(queries) != len(prefixes):
        raise ValueError("Expected one prefix per question.")
    reference = next(iter(params.values()))
    if not queries:
        return reference.new_empty((0, len(TOKENS)))
    device = reference.device
    lengths = [1 + len(prefix) for prefix in prefixes]
    max_length = max(lengths)
    rows = [(BOS_ID, *prefix, *((EOS_ID,) * (max_length - length)))
            for prefix, length in zip(prefixes, lengths)]
    inputs = dict(question=torch.as_tensor(queries, device=device, dtype=torch.long),
                  prefix=torch.tensor(rows, device=device, dtype=torch.long),
                  lengths=torch.tensor(lengths, device=device, dtype=torch.long))
    logits, _ = functional_call(model, params, (), inputs)
    return logits


def report_logits(model, params, q: int, prefix: tuple):
    return report_batch(model, params, [q], [prefix])[0]
