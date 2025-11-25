import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils


class NMT(nn.Module):
    """Simple Neural Machine Translation Model"""

    def __init__(
        self,
        embed_size: int,
        hidden_size: int,
        src_vocab_size: int,
        tgt_vocab_size: int,
        src_pad_token_idx: int = 0,
        tgt_pad_token_idx: int = 0,
        dropout_rate: float = 0.2,
    ) -> None:
        super().__init__()

        self.source_embeddings = nn.Embedding(src_vocab_size, embed_size, padding_idx=src_pad_token_idx)
        self.target_embeddings = nn.Embedding(tgt_vocab_size, embed_size, padding_idx=tgt_pad_token_idx)

        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.src_pad_token_idx = src_pad_token_idx
        self.tgt_pad_token_idx = tgt_pad_token_idx
        self.dropout_rate = dropout_rate

        self.encoder = nn.LSTM(embed_size, hidden_size, bidirectional=True)
        self.decoder = nn.LSTMCell(embed_size + hidden_size, hidden_size)

        self.h_projection = nn.Linear(hidden_size * 2, hidden_size, bias=False)
        self.c_projection = nn.Linear(hidden_size * 2, hidden_size, bias=False)
        self.att_projection = nn.Linear(hidden_size * 2, hidden_size, bias=False)

        self.combined_output_projection = nn.Linear(hidden_size * 3, hidden_size, bias=False)
        self.target_vocab_projection = nn.Linear(hidden_size, tgt_vocab_size, bias=False)

        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, source, target):
        source_lengths = (source != self.src_pad_token_idx).sum(dim=0).tolist()

        enc_hiddens, dec_init_state = self.encode(source, source_lengths)
        enc_masks = self.generate_sent_masks(enc_hiddens, source_lengths)

        combined_outputs = self.decode(enc_hiddens, enc_masks, dec_init_state, target)
        P = F.log_softmax(self.target_vocab_projection(combined_outputs), dim=-1)

        target_masks = (target != self.tgt_pad_token_idx).float()
        target_gold_words_log_prob = torch.gather(
            P, index=target[1:].unsqueeze(-1), dim=-1
        ).squeeze(-1) * target_masks[1:]

        scores = target_gold_words_log_prob.sum(dim=0)
        return scores

    def encode(self, source_padded, source_lengths):
        X = self.source_embeddings(source_padded)

        X_packed = nn.utils.rnn.pack_padded_sequence(X, source_lengths, enforce_sorted=False)
        enc_hiddens_packed, (last_hidden, last_cell) = self.encoder(X_packed)
        enc_hiddens, _ = nn.utils.rnn.pad_packed_sequence(enc_hiddens_packed)

        enc_hiddens = enc_hiddens.permute(1, 0, 2)

        init_decoder_hidden = self.h_projection(torch.cat((last_hidden[0], last_hidden[1]), dim=1))
        init_decoder_cell = self.c_projection(torch.cat((last_cell[0], last_cell[1]), dim=1))

        dec_init_state = (init_decoder_hidden, init_decoder_cell)
        return enc_hiddens, dec_init_state

    def decode(self, enc_hiddens, enc_masks, dec_init_state, target_padded):
        target_padded = target_padded[:-1]

        dec_state = dec_init_state

        batch_size = enc_hiddens.size(0)
        o_prev = torch.zeros(batch_size, self.hidden_size, device=self.device)

        combined_outputs = []

        enc_hiddens_proj = self.att_projection(enc_hiddens)
        Y = self.target_embeddings(target_padded)

        for Y_t in torch.split(Y, 1, dim=0):
            Y_t = Y_t.squeeze(0)
            Ybar_t = torch.cat((Y_t, o_prev), dim=1)

            dec_state, o_t, _ = self.step(
                Ybar_t, dec_state, enc_hiddens, enc_hiddens_proj, enc_masks
            )

            combined_outputs.append(o_t)
            o_prev = o_t

        combined_outputs = torch.stack(combined_outputs, dim=0)
        return combined_outputs

    def step(
        self,
        Ybar_t,
        dec_state,
        enc_hiddens,
        enc_hiddens_proj,
        enc_masks,
    ):
        dec_hidden, dec_cell = self.decoder(Ybar_t, dec_state)
        dec_state = (dec_hidden, dec_cell)

        # e_t = enc_hiddens_proj @ dec_hidden
        e_t = torch.bmm(enc_hiddens_proj, dec_hidden.unsqueeze(2)).squeeze(2)

        # Apply mask: 1 = pad → mask out
        if enc_masks is not None:
            e_t = e_t.masked_fill(enc_masks.bool(), float("-inf"))

        alpha_t = F.softmax(e_t, dim=1)

        c_t = torch.bmm(alpha_t.unsqueeze(1), enc_hiddens).squeeze(1)

        U_t = torch.cat([dec_hidden, c_t], dim=1)

        v_t = self.combined_output_projection(U_t)
        o_t = torch.tanh(v_t)
        o_t = self.dropout(o_t)

        return dec_state, o_t, alpha_t

    def generate_sent_masks(self, enc_hiddens, source_lengths):
        enc_masks = torch.zeros(enc_hiddens.size(0), enc_hiddens.size(1), dtype=torch.float)
        for e_id, src_len in enumerate(source_lengths):
            enc_masks[e_id, src_len:] = 1
        return enc_masks.to(self.device)

    def generate(self, src_sent, tgt_start_token_id, tgt_end_token_id, max_decoding_time_step=70, output_attentions=False):
        src_encodings, dec_init_vec = self.encode(src_sent, [len(src_sent)])
        src_encodings_att_linear = self.att_projection(src_encodings)

        h_tm1 = dec_init_vec
        att_tm1 = torch.zeros(1, self.hidden_size, device=self.device)

        y_t = torch.tensor([tgt_start_token_id], dtype=torch.long, device=self.device)

        decoded_word_ids = []
        attention_scores = []

        for t in range(max_decoding_time_step):
            y_t_embed = self.target_embeddings(y_t)
            x = torch.cat([y_t_embed, att_tm1], dim=-1)

            (h_t, cell_t), att_t, scores = self.step(
                x,
                h_tm1,
                src_encodings,
                src_encodings_att_linear,
                enc_masks=None,
            )

            log_p_t = F.log_softmax(self.target_vocab_projection(att_t), dim=-1)
            if output_attentions:
                attention_scores.append(scores)

            y_t = torch.argmax(log_p_t, dim=-1)

            if y_t.item() == tgt_end_token_id:
                break
            else:
                decoded_word_ids.append(y_t.item())

            h_tm1 = (h_t, cell_t)
            att_tm1 = att_t

        if output_attentions:
            return decoded_word_ids, torch.stack(attention_scores).squeeze(1)

        return decoded_word_ids

    @property
    def device(self):
        return self.source_embeddings.weight.device

    @staticmethod
    def load(model_path):
        params = torch.load(model_path, map_location=lambda storage, loc: storage)
        model = NMT(**params["args"])
        model.load_state_dict(params["state_dict"])
        return model

    def save(self, path):
        print(f"save model parameters to [{path}]")
        params = {
            "args": dict(
                embed_size=self.embed_size,
                hidden_size=self.hidden_size,
                src_vocab_size=self.src_vocab_size,
                tgt_vocab_size=self.tgt_vocab_size,
                src_pad_token_idx=self.src_pad_token_idx,
                tgt_pad_token_idx=self.tgt_pad_token_idx,
                dropout_rate=self.dropout_rate,
            ),
            "state_dict": self.state_dict(),
        }
        torch.save(params, path)
