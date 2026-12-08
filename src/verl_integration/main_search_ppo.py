"""Native `veRL >= 0.5` multi-turn Search-R1 GRPO trainer entrypoint.

Wraps `RayPPOTrainer.actor_rollout_wg.generate_sequences` with an iterative multi-turn
`<think> -> <search> -> /retrieve -> <information> -> <answer>` rollout loop that:
1. Executes Turn 1..B (`max_turns`) against vLLM (`detokenize=True`, stopping on `</search>`
   and `</answer>`), dispatching only still-active trajectories on subsequent turns (padded
   with `pad_dataproto_to_divisor` so any `N_GPUS` DP world size divides cleanly).
2. Queries the local BM25 + LRU cache HTTP `/retrieve` server for all `<search>` actions in
   batch and injects `<information>...</information>` observation tokens.
3. Populates `DataProto.batch["response_mask"]`:
   - When `state_masking=True` (Main / Ours): `1` strictly on LLM-generated tokens and `0`
     on `<information>` + padding tokens (**Retrieved Token Loss Masking**).
   - When `state_masking=False` (Ablation): `1` on all valid response + `<information>`
     tokens and `0` only on padding tokens.
"""

from __future__ import annotations

from pathlib import Path
import os
import socket
import sys
import time
from typing import Any, Dict, List

import hydra
import numpy as np
from omegaconf import OmegaConf
import ray
from tensordict import TensorDict
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler
from verl.trainer.ppo.ray_trainer import RayPPOTrainer, ResourcePoolManager, Role
from verl.trainer.ppo.reward import load_reward_manager
from verl.utils.device import is_cuda_available

from src.retriever.protocol import format_information_block, parse_llm_action
from src.retriever.server import HTTPRetrieverClient


def _strip_pad_tokens(row_ids: List[int], pad_token_id: int, attn_row: List[int]) -> List[int]:
    return [tok for tok, m in zip(row_ids, attn_row) if m == 1 and tok != pad_token_id]


class MultiTurnSearchRolloutWrapper:
    """Transparent proxy around `actor_rollout_wg` intercepting `generate_sequences`."""

    def __init__(
        self,
        worker_group: Any,
        tokenizer: Any,
        retriever_url: str,
        topk: int = 3,
        max_turns: int = 4,
        max_response_length: int = 2048,
        max_obs_length: int = 512,
        state_masking: bool = True,
    ) -> None:
        self._wg = worker_group
        self.tokenizer = tokenizer
        base_url = retriever_url[:-9] if retriever_url.endswith("/retrieve") else retriever_url
        self.retriever = HTTPRetrieverClient(base_url=base_url, default_topk=topk, timeout_sec=30.0)
        self.topk = int(topk)
        self.max_turns = max(1, int(max_turns))
        self.max_response_length = int(max_response_length)
        self.max_obs_length = int(max_obs_length)
        self.state_masking = bool(state_masking)
        self.pad_token_id = (
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wg, name)

    def _build_running_prompt_proto(
        self,
        raw_token_lists: List[List[int]],
        meta_info: Dict[str, Any],
    ) -> DataProto:
        """Left-pad variable-length running contexts into a valid `DataProto` for vLLM."""
        bsz = len(raw_token_lists)
        max_len = max(len(seq) for seq in raw_token_lists)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

        for i, seq in enumerate(raw_token_lists):
            slen = len(seq)
            if slen > 0:
                input_ids[i, max_len - slen :] = torch.tensor(seq, dtype=torch.long)
                attention_mask[i, max_len - slen :] = 1

        position_ids = torch.clamp(torch.cumsum(attention_mask, dim=-1) - 1, min=0)
        raw_prompt_ids = np.empty(bsz, dtype=object)
        for i, seq in enumerate(raw_token_lists):
            raw_prompt_ids[i] = list(seq)

        td = TensorDict(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            },
            batch_size=[bsz],
        )
        out = DataProto(batch=td, non_tensor_batch={"raw_prompt_ids": raw_prompt_ids})
        out.meta_info = dict(meta_info)
        return out

    def _call_wg_padded(self, sub_proto: DataProto) -> DataProto:
        divisor = getattr(self._wg, "world_size", 1)
        padded, pad_size = pad_dataproto_to_divisor(sub_proto, divisor)
        out_padded = self._wg.generate_sequences(padded)
        if pad_size > 0:
            out = unpad_dataproto(out_padded, pad_size=pad_size)
            out.meta_info = out_padded.meta_info
            return out
        return out_padded

    def generate_sequences(self, prompts: DataProto) -> DataProto:
        t_start = time.perf_counter()
        orig_prompts = prompts.batch["input_ids"]          # [N, P]
        orig_attn = prompts.batch["attention_mask"]        # [N, P]
        orig_pos = prompts.batch["position_ids"]           # [N, P]
        bsz = orig_prompts.size(0)

        # Extract clean unpadded prompt token lists per trajectory
        base_prompt_lists: List[List[int]] = []
        if "raw_prompt_ids" in prompts.non_tensor_batch:
            for item in prompts.non_tensor_batch["raw_prompt_ids"]:
                base_prompt_lists.append(list(item) if not isinstance(item, list) else list(item))
        else:
            for i in range(bsz):
                valid_mask = orig_attn[i].bool()
                base_prompt_lists.append(orig_prompts[i][valid_mask].tolist())

        resp_tokens_per_traj: List[List[int]] = [[] for _ in range(bsz)]
        info_mask_per_traj: List[List[int]] = [[] for _ in range(bsz)]
        active_indices: List[int] = list(range(bsz))

        base_meta = dict(prompts.meta_info)

        for turn_idx in range(self.max_turns):
            if not active_indices:
                break

            running_seqs = [
                base_prompt_lists[idx] + resp_tokens_per_traj[idx] for idx in active_indices
            ]
            sub_proto = self._build_running_prompt_proto(running_seqs, base_meta)
            gen_out = self._call_wg_padded(sub_proto)
            raw_resps = gen_out.batch["responses"]  # [len(active), R_step]

            next_active: List[int] = []
            pending_queries: List[str] = []
            search_traj_indices: List[int] = []

            for local_i, traj_i in enumerate(active_indices):
                remaining = self.max_response_length - len(resp_tokens_per_traj[traj_i])
                if remaining <= 0:
                    continue

                row_toks = raw_resps[local_i].tolist()
                # Strip trailing right-padding tokens
                while row_toks and row_toks[-1] == self.pad_token_id:
                    row_toks.pop()
                raw_text = self.tokenizer.decode(row_toks, skip_special_tokens=False)
                action = parse_llm_action(raw_text)

                clean_ids = self.tokenizer.encode(action.truncated_response, add_special_tokens=False)
                if not clean_ids and row_toks:
                    clean_ids = row_toks[:remaining]
                clean_ids = clean_ids[:remaining]

                resp_tokens_per_traj[traj_i].extend(clean_ids)
                info_mask_per_traj[traj_i].extend([1] * len(clean_ids))

                is_last_turn = turn_idx == (self.max_turns - 1)
                still_has_budget = (self.max_response_length - len(resp_tokens_per_traj[traj_i])) > 16

                if action.action_type == "search" and not is_last_turn and still_has_budget:
                    pending_queries.append(action.content)
                    search_traj_indices.append(traj_i)

            if pending_queries:
                batch_docs = self.retriever.batch_search(
                    pending_queries, topk=self.topk, return_scores=True
                )
                for traj_i, docs in zip(search_traj_indices, batch_docs):
                    remaining = self.max_response_length - len(resp_tokens_per_traj[traj_i])
                    if remaining <= 0:
                        continue
                    obs_str = format_information_block(docs)
                    obs_ids = self.tokenizer.encode(obs_str, add_special_tokens=False)
                    obs_ids = obs_ids[: min(self.max_obs_length, remaining)]
                    if obs_ids:
                        resp_tokens_per_traj[traj_i].extend(obs_ids)
                        # Retrieved Token Loss Masking: 0 when state_masking=True, 1 in no-mask ablation!
                        obs_mask_val = 0 if self.state_masking else 1
                        info_mask_per_traj[traj_i].extend([obs_mask_val] * len(obs_ids))
                        if len(resp_tokens_per_traj[traj_i]) < self.max_response_length:
                            next_active.append(traj_i)

            active_indices = next_active

        # Pack all `bsz` trajectories into fixed `[bsz, max_response_length]` right-padded tensors
        R = self.max_response_length
        responses = torch.full((bsz, R), self.pad_token_id, dtype=orig_prompts.dtype)
        resp_attn_mask = torch.zeros((bsz, R), dtype=orig_attn.dtype)
        response_loss_mask = torch.zeros((bsz, R), dtype=orig_attn.dtype)

        for i in range(bsz):
            r_toks = resp_tokens_per_traj[i][:R]
            r_mask = info_mask_per_traj[i][:R]
            rlen = len(r_toks)
            if rlen > 0:
                responses[i, :rlen] = torch.tensor(r_toks, dtype=orig_prompts.dtype)
                resp_attn_mask[i, :rlen] = 1
                response_loss_mask[i, :rlen] = torch.tensor(r_mask, dtype=orig_attn.dtype)
            else:
                # Guard against empty response causing NaN in masked_mean
                responses[i, 0] = self.pad_token_id
                resp_attn_mask[i, 0] = 1
                response_loss_mask[i, 0] = 1

        seq = torch.cat([orig_prompts, responses], dim=-1)
        attention_mask = torch.cat([orig_attn, resp_attn_mask], dim=-1)

        delta_pos = torch.arange(1, R + 1, device=orig_pos.device, dtype=orig_pos.dtype).unsqueeze(0).expand(bsz, -1)
        if orig_pos.dim() == 3:
            delta_pos = delta_pos.view(bsz, 1, -1).expand(bsz, 3, -1)
        response_pos = orig_pos[..., -1:] + delta_pos
        position_ids = torch.cat([orig_pos, response_pos], dim=-1)

        batch_td = TensorDict(
            {
                "prompts": orig_prompts,
                "responses": responses,
                "input_ids": seq,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "response_mask": response_loss_mask,
            },
            batch_size=[bsz],
        )
        out_proto = DataProto(batch=batch_td)
        out_proto.meta_info = {"timing": {"gen_multiturn_search": time.perf_counter() - t_start}}
        return out_proto


@ray.remote(num_cpus=1)
class SearchTaskRunner:
    """Ray task runner wiring `MultiTurnSearchRolloutWrapper` into `RayPPOTrainer`."""

    def run(self, config: Any) -> None:
        from pprint import pprint
        from verl.utils import hf_processor, hf_tokenizer
        from verl.utils.dataset.rl_dataset import collate_fn
        from verl.utils.fs import copy_to_local

        print(f"[Agentic-Search-R1] TaskRunner host={socket.gethostname()} pid={os.getpid()}")
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False),
        )
        trust_remote_code = config.data.get("trust_remote_code", True)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        from verl.single_controller.ray import RayWorkerGroup
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker

        role_worker_mapping = {
            Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
            Role.Critic: ray.remote(CriticWorker),
        }
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
        }
        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
            mapping[Role.RefPolicy] = global_pool_id

        reward_fn = load_reward_manager(
            config, tokenizer, num_examine=1, **config.reward_model.get("reward_kwargs", {})
        )
        val_reward_fn = load_reward_manager(
            config, tokenizer, num_examine=1, **config.reward_model.get("reward_kwargs", {})
        )
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        train_dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, processor, is_train=True)
        val_dataset = create_rl_dataset(config.data.val_files, config.data, tokenizer, processor, is_train=False)
        train_sampler = create_rl_sampler(config.data, train_dataset)

        trainer = RayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=RayWorkerGroup,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
            device_name=config.trainer.device,
        )
        trainer.init_workers()

        # Wrap `actor_rollout_wg` with multi-turn Search-R1 + Retrieved Token Masking manager!
        search_cfg = config.get("search_r1", {})
        retriever_url = str(search_cfg.get("retriever_url", "http://127.0.0.1:8000/retrieve"))
        topk = int(search_cfg.get("topk", 3))
        max_turns = int(search_cfg.get("max_turns", 4))
        max_obs_length = int(search_cfg.get("max_obs_length", 512))
        state_masking = bool(search_cfg.get("state_masking", True))

        print(
            f"[Agentic-Search-R1] Wrapping actor_rollout_wg -> "
            f"retriever={retriever_url}, topk={topk}, max_turns={max_turns}, state_masking={state_masking}"
        )
        trainer.actor_rollout_wg = MultiTurnSearchRolloutWrapper(
            worker_group=trainer.actor_rollout_wg,
            tokenizer=tokenizer,
            retriever_url=retriever_url,
            topk=topk,
            max_turns=max_turns,
            max_response_length=int(config.data.max_response_length),
            max_obs_length=max_obs_length,
            state_masking=state_masking,
        )
        trainer.fit()


@hydra.main(config_path="pkg://verl.trainer.config", config_name="ppo_trainer", version_base=None)
def main(config: Any) -> None:
    if not ray.is_initialized():
        env = get_ppo_ray_runtime_env()
        env.setdefault("env_vars", {})["PYTHONPATH"] = f"{REPO_ROOT}:{os.environ.get('PYTHONPATH', '')}"
        env["env_vars"]["OMP_NUM_THREADS"] = "4"
        ray.init(runtime_env=env, num_cpus=config.ray_init.num_cpus)

    runner = SearchTaskRunner.remote()
    ray.get(runner.run.remote(config))


if __name__ == "__main__":
    assert is_cuda_available, "CUDA GPU is required for veRL GRPO training."
    main()
