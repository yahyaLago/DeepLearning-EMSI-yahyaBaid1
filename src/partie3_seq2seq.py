"""
Partie III — Modèles récurrents et traduction Seq2Seq EN→FR.

Corpus ManyThings (fra-eng), comparaison RNN/LSTM/GRU, décodage glouton/beam, BLEU.
"""
from __future__ import annotations

import math
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .corpus import load_parallel_pairs
from .vocab_utils import basic_english_tokenizer, build_vocab
from .experiment_io import (
    FIG_STYLE,
    append_global_summary,
    apply_plot_style,
    save_figure,
    save_metrics,
    save_table,
)

RNG_SEED = 2026
MAX_SEQ_LEN = 30
BATCH_SIZE = 48
EMBED_SIZE = 96
HIDDEN_SIZE = 192
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


class ParallelCorpusDataset(Dataset):
    def __init__(self, pairs, src_vocab, tgt_vocab, tokenizer, max_len: int = MAX_SEQ_LEN):
        self.items = []
        for source, target in pairs:
            src_ids = [src_vocab[t] for t in tokenizer(source)][: max_len - 2]
            tgt_ids = [tgt_vocab[t] for t in tokenizer(target)][: max_len - 2]
            self.items.append(
                (
                    torch.tensor(src_ids, dtype=torch.long),
                    torch.tensor(tgt_ids, dtype=torch.long),
                )
            )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class LanguageModelCell(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_index: int,
        cell_type: str = "gru",
        hidden: int = HIDDEN_SIZE,
        embed: int = EMBED_SIZE,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed, padding_idx=pad_index)
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell_type]
        self.recurrent = rnn_cls(embed, hidden, batch_first=True)
        self.readout = nn.Linear(hidden, vocab_size)
        self.cell_type = cell_type

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.recurrent(self.embedding(tokens))
        return self.readout(encoded)


class SourceEncoder(nn.Module):
    def __init__(self, vocab_size: int, pad_index: int, embed: int = EMBED_SIZE, hidden: int = HIDDEN_SIZE):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed, padding_idx=pad_index)
        self.gru = nn.GRU(embed, hidden, batch_first=True)

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        _, context = self.gru(self.embedding(source))
        return context


class TargetDecoder(nn.Module):
    def __init__(self, vocab_size: int, pad_index: int, embed: int = EMBED_SIZE, hidden: int = HIDDEN_SIZE):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed, padding_idx=pad_index)
        self.gru = nn.GRU(embed, hidden, batch_first=True)
        self.projection = nn.Linear(hidden, vocab_size)

    def forward(self, target_in: torch.Tensor, context: torch.Tensor):
        outputs, new_context = self.gru(self.embedding(target_in), context)
        return self.projection(outputs), new_context


class EncoderDecoderTranslator(nn.Module):
    def __init__(self, encoder: SourceEncoder, decoder: TargetDecoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, source: torch.Tensor, target_in: torch.Tensor) -> torch.Tensor:
        context = self.encoder(source)
        logits, _ = self.decoder(target_in, context)
        return logits


def token_level_loss(logits: torch.Tensor, targets: torch.Tensor, pad_index: int) -> tuple[float, int]:
    flat_loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=pad_index,
        reduction="sum",
    )
    valid_tokens = (targets != pad_index).sum().item()
    return flat_loss / max(valid_tokens, 1), valid_tokens


def run(export: bool = True, lm_epochs: int = 3, s2s_epochs: int = 5) -> dict:
    random.seed(RNG_SEED)
    torch.manual_seed(RNG_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device PyTorch : {device}")

    tokenizer = basic_english_tokenizer
    train_pairs, val_pairs = load_parallel_pairs(max_train=9000, max_val=900)

    src_vocab = build_vocab(tokenizer, train_pairs, lang_idx=0, specials=SPECIAL_TOKENS, min_freq=3)
    tgt_vocab = build_vocab(tokenizer, train_pairs, lang_idx=1, specials=SPECIAL_TOKENS, min_freq=3)

    pad_src = src_vocab["<pad>"]
    pad_tgt = tgt_vocab["<pad>"]
    bos_tgt = tgt_vocab["<bos>"]
    eos_tgt = tgt_vocab["<eos>"]

    def collate_fn(batch):
        src_list, tgt_list = zip(*batch)
        src_padded = pad_sequence(src_list, batch_first=True, padding_value=pad_src)
        tgt_input = [torch.tensor([bos_tgt] + tgt.tolist(), dtype=torch.long) for tgt in tgt_list]
        tgt_output = [torch.tensor(tgt.tolist() + [eos_tgt], dtype=torch.long) for tgt in tgt_list]
        return (
            src_padded,
            pad_sequence(tgt_input, batch_first=True, padding_value=pad_tgt),
            pad_sequence(tgt_output, batch_first=True, padding_value=pad_tgt),
        )

    train_loader = DataLoader(
        ParallelCorpusDataset(train_pairs, src_vocab, tgt_vocab, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
    )

    perplexity_by_cell: dict[str, float] = {}
    for cell in ("rnn", "lstm", "gru"):
        lm = LanguageModelCell(len(src_vocab), pad_src, cell_type=cell).to(device)
        optimizer = torch.optim.Adam(lm.parameters(), lr=8e-4)

        for epoch in range(lm_epochs):
            lm.train()
            total_loss, token_count = 0.0, 0
            for src_batch, _, _ in train_loader:
                src_batch = src_batch.to(device)
                inputs, targets = src_batch[:, :-1], src_batch[:, 1:]
                logits = lm(inputs)
                loss, n_tokens = token_level_loss(logits, targets, pad_src)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(lm.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item() * n_tokens
                token_count += n_tokens

            ppl = math.exp(total_loss / token_count)
            print(f"  LM-{cell.upper()} époque {epoch + 1}/{lm_epochs} | perplexité={ppl:.2f}")

        perplexity_by_cell[cell] = ppl

    translator = EncoderDecoderTranslator(
        SourceEncoder(len(src_vocab), pad_src),
        TargetDecoder(len(tgt_vocab), pad_tgt),
    ).to(device)
    s2s_optimizer = torch.optim.Adam(translator.parameters(), lr=8e-4)
    seq2seq_loss_curve: list[float] = []

    for epoch in range(s2s_epochs):
        translator.train()
        running_loss, token_count = 0.0, 0
        start = time.time()

        for src_batch, tgt_in, tgt_out in train_loader:
            src_batch = src_batch.to(device)
            tgt_in = tgt_in.to(device)
            tgt_out = tgt_out.to(device)

            logits = translator(src_batch, tgt_in)
            loss, n_tokens = token_level_loss(logits, tgt_out, pad_tgt)
            s2s_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(translator.parameters(), max_norm=1.0)
            s2s_optimizer.step()

            running_loss += loss.item() * n_tokens
            token_count += n_tokens

        avg_loss = running_loss / token_count
        seq2seq_loss_curve.append(avg_loss)
        print(
            f"  Seq2Seq époque {epoch + 1}/{s2s_epochs} | "
            f"loss/token={avg_loss:.4f} ({time.time() - start:.0f}s)"
        )

    def decode_sentence(sentence: str, strategy: str = "greedy", beam_size: int = 4) -> str:
        translator.eval()
        src_tensor = torch.tensor(
            [[src_vocab[t] for t in tokenizer(sentence)]],
            device=device,
        )
        context = translator.encoder(src_tensor)

        if strategy == "greedy":
            token_ids = [bos_tgt]
            hidden = context
            for _ in range(MAX_SEQ_LEN):
                step_in = torch.tensor([[token_ids[-1]]], device=device)
                logits, hidden = translator.decoder(step_in, hidden)
                next_id = logits[:, -1, :].argmax(dim=-1).item()
                token_ids.append(next_id)
                if next_id == eos_tgt:
                    break
            sequence = token_ids
        else:
            beams = [([bos_tgt], context, 0.0)]
            for _ in range(MAX_SEQ_LEN):
                candidates = []
                for seq, hidden, score in beams:
                    if seq[-1] == eos_tgt:
                        candidates.append((seq, hidden, score))
                        continue
                    step_in = torch.tensor([[seq[-1]]], device=device)
                    logits, new_hidden = translator.decoder(step_in, hidden)
                    log_probs = F.log_softmax(logits[:, -1, :], dim=-1).squeeze(0)
                    top = log_probs.topk(beam_size)
                    for idx in range(top.values.size(0)):
                        token_id = top.indices[idx].item()
                        candidates.append(
                            (seq + [token_id], new_hidden, score + top.values[idx].item())
                        )
                beams = sorted(candidates, key=lambda item: item[2] / len(item[0]), reverse=True)[
                    :beam_size
                ]
            sequence = beams[0][0] if beams else [bos_tgt]

        vocabulary = tgt_vocab.get_itos()
        words = []
        for token_id in sequence:
            word = vocabulary[token_id]
            if word == "<eos>":
                break
            if word not in ("<pad>", "<bos>"):
                words.append(word)
        return " ".join(words)

    try:
        import sacrebleu

        def compute_bleu(sample_size: int = 70, strategy: str = "greedy") -> float:
            hypotheses, references = [], []
            for source, reference in val_pairs[:sample_size]:
                hypotheses.append(decode_sentence(source, strategy=strategy))
                references.append([" ".join(tokenizer(reference))])
            return sacrebleu.corpus_bleu(hypotheses, references).score
    except ImportError:
        def compute_bleu(sample_size: int = 70, strategy: str = "greedy") -> float:
            return 0.0

    bleu_greedy = compute_bleu(70, "greedy")
    bleu_beam = compute_bleu(70, "beam")
    print(f"  BLEU (greedy)={bleu_greedy:.2f} | BLEU (beam)={bleu_beam:.2f}")

    output = {
        "device": str(device),
        "seed": RNG_SEED,
        "corpus": "fra-eng (ManyThings)",
        "perplexite_finale": perplexity_by_cell,
        "seq2seq_loss_finale": seq2seq_loss_curve[-1],
        "bleu_greedy": bleu_greedy,
        "bleu_beam": bleu_beam,
    }

    if export:
        apply_plot_style()
        colors = FIG_STYLE["palette"]
        cells = list(perplexity_by_cell.keys())
        values = list(perplexity_by_cell.values())

        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        bars = ax.bar(cells, values, color=[colors[i] for i in range(len(cells))], edgecolor="#333333")
        ax.set_ylabel("Perplexité (train)")
        ax.set_title("Comparaison des cellules récurrentes sur la langue source")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.1f}", ha="center", va="bottom")
        save_figure(fig, "partie3", "perplexite_rnn_lstm_gru.png")

        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(
            range(1, len(seq2seq_loss_curve) + 1),
            seq2seq_loss_curve,
            color=colors[0],
            marker="D",
            linewidth=2,
        )
        ax.set_title("Convergence de la perte Seq2Seq")
        ax.set_xlabel("Époque")
        ax.set_ylabel("Perte moyenne par token")
        save_figure(fig, "partie3", "courbe_seq2seq_loss.png")

        save_table("partie3", perplexity_by_cell, "perplexite_comparaison.csv")
        save_metrics("partie3", output)
        append_global_summary({"partie": "III_Seq2Seq", **output})

    return output
