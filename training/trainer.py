"""Trainer: SALAD 모델 학습 루프."""

import os
from typing import Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from salad.model import SALADModel
from .dataset import SALADDataset


class Trainer:
    """SALAD 학습 관리자.

    CE + 0.1 * FlowMatching MSE 가중합 손실로 학습한다.
    """

    def __init__(
        self,
        model: SALADModel,
        device: str = "cuda",
        lr: float = 3e-4,
        weight_decay: float = 0.01,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None

    def train_epoch(self, dataloader: DataLoader) -> tuple[float, dict]:
        """1 에폭 학습 후 (평균 loss, 세부 loss dict) 반환."""
        self.model.train()
        total_loss = 0.0
        accum = {"ce_loss": 0.0, "fm_loss": 0.0, "convergence_loss": 0.0}
        n_batches = 0

        for input_ids, target_ids in dataloader:
            input_ids = input_ids.to(self.device)
            target_ids = target_ids.to(self.device)

            self.optimizer.zero_grad()
            _, _, loss, loss_dict = self.model(input_ids, target_ids)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            for k in accum:
                v = loss_dict.get(k)
                if v is not None:
                    accum[k] += v.item() if hasattr(v, "item") else float(v)
            n_batches += 1

        if self.scheduler:
            self.scheduler.step()

        avg = total_loss / n_batches
        avg_detail = {k: v / n_batches for k, v in accum.items()}
        return avg, avg_detail

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> float:
        """평가 후 평균 loss 반환."""
        self.model.eval()
        total_loss = 0.0

        for input_ids, target_ids in dataloader:
            input_ids = input_ids.to(self.device)
            target_ids = target_ids.to(self.device)

            _, _, loss, _ = self.model(input_ids, target_ids)
            total_loss += loss.item()

        return total_loss / len(dataloader)

    def save_checkpoint(self, path: str, epoch: int, loss: float) -> None:
        """체크포인트 저장."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "loss": loss,
            },
            path,
        )

    def load_checkpoint(self, path: str) -> tuple[int, float]:
        """체크포인트 로드, (epoch, loss) 반환."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        return ckpt["epoch"], ckpt["loss"]

    def train(
        self,
        train_data: list[tuple[str, str]],
        epochs: int,
        batch_size: int = 16,
        val_data: Optional[list[tuple[str, str]]] = None,
        max_len: int = 256,
        max_answer_len: Optional[int] = None,
        ckpt_dir: str = "checkpoints",
        ckpt_every: int = 100,
        ckpt_prefix: str = "phase25",
    ) -> dict[str, list]:
        """전체 학습 루프 실행.

        Args:
            ckpt_dir: 중간 체크포인트 저장 디렉터리
            ckpt_every: N epoch마다 체크포인트 저장 (0이면 저장 안 함)
            max_answer_len: 답변 최대 토큰 수 (None이면 제한 없음)
            ckpt_prefix: 체크포인트 파일명 접두사
        """
        train_dataset = SALADDataset(
            train_data, self.model.tokenizer, max_len,
            max_answer_len=max_answer_len,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=SALADDataset.collate_fn,
        )

        val_loader = None
        if val_data:
            val_dataset = SALADDataset(
                val_data, self.model.tokenizer, max_len,
                max_answer_len=max_answer_len,
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                collate_fn=SALADDataset.collate_fn,
            )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs
        )

        results: dict[str, list] = {"train_losses": [], "val_losses": [], "details": []}

        pbar = tqdm(range(epochs), desc="Training")
        for epoch in pbar:
            epoch_num = epoch + 1
            train_loss, detail = self.train_epoch(train_loader)
            results["train_losses"].append(train_loss)
            results["details"].append(detail)

            val_str = ""
            if val_loader:
                val_loss = self.evaluate(val_loader)
                results["val_losses"].append(val_loss)
                val_str = f" | Val: {val_loss:.4f}"

            conv = detail.get("convergence_loss", 0)
            pbar.set_postfix_str(
                f"Loss: {train_loss:.4f} | CE: {detail['ce_loss']:.4f}"
                f" | Conv: {conv:.3f}{val_str}"
            )

            if ckpt_every > 0 and epoch_num % ckpt_every == 0:
                path = os.path.join(ckpt_dir, f"{ckpt_prefix}_ep{epoch_num}.pt")
                self.save_checkpoint(path, epoch_num, train_loss)
                tqdm.write(f"  [ckpt] {path} 저장 (loss: {train_loss:.4f})")

        return results
