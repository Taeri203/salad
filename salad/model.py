"""SALADModel: Mamba(기억) → SuperpositionZone(사고) → FlowMatching(표현) 통합 모델."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import SALADTokenizer
from .memory import SequenceMemory
from .superposition import SuperpositionZone
from .flow import FlowMatchingHead


class SALADModel(nn.Module):
    """SALAD v3.0 통합 모델.

    파이프라인: Embedding → SequenceMemory → SuperpositionZone × N → FlowMatchingHead
    손실: CE + 0.1 * FlowMatching MSE
    """

    def __init__(
        self,
        vocab_size: int | None = None,
        hidden: int = 256,
        heads: int = 8,
        num_layers: int = 4,
        max_iter: int = 20,
        threshold: float = 0.01,
        flow_steps: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.tokenizer = SALADTokenizer()
        self._vocab_size = vocab_size or self.tokenizer.vocab_size
        self.hidden = hidden

        self.embedding = nn.Embedding(self._vocab_size, hidden, padding_idx=0)
        self.pos_enc = nn.Embedding(4096, hidden)
        self.memory = SequenceMemory(hidden)
        self.layers = nn.ModuleList(
            [
                SuperpositionZone(hidden, heads, max_iter, threshold, dropout, causal=True)
                for _ in range(num_layers)
            ]
        )
        self.flow_head = FlowMatchingHead(hidden, self._vocab_size, flow_steps)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def forward(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor | None = None,
        reset_memory: bool = False,
    ) -> tuple:
        """모델 forward pass.

        Returns:
            target_ids 없을 때: (logits, total_iters)
            target_ids 있을 때: (logits, total_iters, total_loss, loss_dict)
        """
        B, S = input_ids.shape
        positions = torch.arange(S, device=input_ids.device).unsqueeze(0).expand(B, S)

        x = self.embedding(input_ids) + self.pos_enc(positions)

        x, state = self.memory(x, reset=reset_memory)
        memory_output = x

        total_iters = 0
        iter_counts: list[int] = []
        last_deltas: list[torch.Tensor] = []
        for layer in self.layers:
            x, n_iter, _, last_delta = layer(x)
            total_iters += n_iter
            iter_counts.append(n_iter)
            if last_delta is not None:
                last_deltas.append(last_delta)

        logits = self.flow_head(x)

        if target_ids is not None:
            ce_loss = F.cross_entropy(
                logits.view(-1, self._vocab_size),
                target_ids.view(-1),
                ignore_index=0,
            )

            answer_mask = target_ids != 0
            x1_emb = self.embedding(target_ids).detach()
            if answer_mask.any():
                fm_loss = self.flow_head.compute_loss(
                    memory_output[answer_mask].unsqueeze(0),
                    x1_emb[answer_mask].unsqueeze(0),
                )
            else:
                fm_loss = torch.tensor(0.0, device=input_ids.device)

            if last_deltas:
                convergence_loss = torch.stack(last_deltas).mean()
            else:
                convergence_loss = torch.tensor(0.0, device=input_ids.device)

            total_loss = ce_loss + 0.1 * fm_loss + 0.05 * convergence_loss
            return logits, total_iters, total_loss, {
                "ce_loss": ce_loss,
                "fm_loss": fm_loss,
                "convergence_loss": convergence_loss,
                "iter_counts": iter_counts,
            }

        return logits, total_iters, iter_counts

    @torch.no_grad()
    def _generate_once(
        self,
        text: str,
        device: str = "cuda",
        max_new_tokens: int = 200,
        temperature: float = 1.0,
    ) -> tuple[str, int, list[int]]:
        """AR 생성: Q + [SEP] → 토큰 순차 생성 → [EOS]에서 중단."""
        import unicodedata

        self.eval()
        q_ids = self.tokenizer.encode(text)
        tokens = q_ids + [self.tokenizer.sep_id]
        total_iters = 0
        iter_counts_list: list[int] = []

        for _ in range(max_new_tokens):
            input_ids = torch.tensor([tokens], device=device)
            logits, n_iters, layer_iters = self(input_ids)
            total_iters += n_iters
            iter_counts_list.extend(layer_iters)

            next_logits = logits[0, -1, :] / max(temperature, 1e-8)
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, 1).item()
            if next_token in (self.tokenizer.eos_id, self.tokenizer.pad_id):
                break
            tokens.append(next_token)

        answer_ids = tokens[len(q_ids) + 1:]
        decoded = self.tokenizer.decode(answer_ids)
        return unicodedata.normalize("NFC", decoded), total_iters, iter_counts_list

    @torch.no_grad()
    def generate(
        self,
        text: str,
        device: str = "cuda",
        max_new_tokens: int = 200,
        refine_rounds: int = 1,
        temperature: float = 1.0,
        return_iter_counts: bool = False,
    ) -> tuple[str, int] | tuple[str, list[int]]:
        """AR 생성 + 무한재귀 정제."""
        answer, total_iters, iter_counts = self._generate_once(
            text, device, max_new_tokens, temperature
        )

        for _ in range(refine_rounds - 1):
            refined_input = text + " " + answer
            answer, iters, more_counts = self._generate_once(
                refined_input, device, max_new_tokens, temperature
            )
            total_iters += iters
            iter_counts.extend(more_counts)

        if return_iter_counts:
            return answer, iter_counts
        return answer, total_iters

    def param_count(self) -> str:
        """학습 가능 파라미터 수를 포맷팅하여 반환."""
        n = sum(p.numel() for p in self.parameters())
        return f"{n:,}"
