# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen4-Exp MTP (multi-token-prediction) draft model.

Qwen4-Exp's MTP head is a *custom* hyper-connection design (not the stock
Qwen3Next MTP):

  * the fc stage takes the target's **wide** hyper-connection residual
    ``[T, hc, n_embd]`` (``hc = hc_count = 4``) plus the token embedding:
    ``pre_fc_norm_hidden`` RMS-normalizes the full ``hc * n_embd`` vector
    (the streams stay distinct), ``fc_hidden`` projects each stream, and the
    normalized, ``fc_embedding``-projected token embedding is added to every
    stream;
  * the resulting wide state is the residual of the single MTP decoder layer,
    a standard ``Qwen4ExpDecoderLayer`` (full attention + hyper-connections +
    MoE);
  * the final output norm is the top-level ``hyper_connection_mixer``
    (a ``HyperConnection`` with ``has_inject=False``).

All MTP weights live under the ``mtp.`` prefix. They follow the checkpoint's
quantization config like the target: in the FP8 checkpoint only the MTP routed
experts are FP8, the rest stays BF16. The MTP layer's QSA indexer is ignored
(attention runs dense on XPU). The speculative decoding framework replaces the
draft's token embedding and LM head with the target's after loading.

The target model exposes the wide residual via ``get_mtp_target_hidden_states``
(see ``Qwen4ExpModel``), mirroring the DeepSeek-V4 XPU MTP hook.
"""

from collections.abc import Iterable
import re

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm.config import VllmConfig, replace, set_current_vllm_config
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    get_draft_quant_config,
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
)
from vllm.models.qwen4_exp.nvidia.model import (
    _QWEN4_EXP_IGNORED_MISSING_SUFFIXES,
    get_qsa_topk_buffer_width,
)
from vllm.models.qwen4_exp.xpu.model import (
    HyperConnection,
    Qwen4ExpDecoderLayer,
    Qwen4ExpMixtureOfExperts,
    Qwen4ExpModel,
)
from vllm.sequence import IntermediateTensors

logger = init_logger(__name__)


def _remap_ignored_layers(
    ignored_layers: list[str],
    mtp_start_layer_idx: int,
) -> list[str]:
    remapped: list[str] = []
    for name in ignored_layers:
        if name.startswith("mtp."):
            new_name = re.sub(
                r"(?<=\.layers\.)\d+",
                lambda m: str(mtp_start_layer_idx + int(m.group(0))),
                name,
            )
            remapped.append(new_name)
        else:
            remapped.append(name)
    return remapped


def _remap_quantized_layers(
    quantized_layers: dict[str, dict],
    mtp_start_layer_idx: int,
) -> dict[str, dict]:
    return {
        _remap_ignored_layers([name], mtp_start_layer_idx)[0]: layer_info
        for name, layer_info in quantized_layers.items()
    }


def _make_draft_vllm_config(
    vllm_config: VllmConfig,
    mtp_start_layer_idx: int,
    num_mtp_layers: int,
) -> VllmConfig:
    speculative_config = vllm_config.speculative_config
    if speculative_config is None or speculative_config.draft_model_config is None:
        raise ValueError("speculative_config.draft_model_config must be set")

    draft_quant_config = get_draft_quant_config(vllm_config)
    if draft_quant_config is not None:
        configure_quant_config(draft_quant_config, Qwen4ExpMTP)
        for attr in ("ignored_layers", "exclude_modules"):
            vals = getattr(draft_quant_config, attr, None)
            if vals:
                setattr(
                    draft_quant_config,
                    attr,
                    _remap_ignored_layers(vals, mtp_start_layer_idx),
                )
        quantized_layers = getattr(draft_quant_config, "quantized_layers", None)
        if quantized_layers:
            setattr(
                draft_quant_config,
                "quantized_layers",
                _remap_quantized_layers(quantized_layers, mtp_start_layer_idx),
            )
    draft_vllm_config = replace(
        vllm_config,
        model_config=speculative_config.draft_model_config,
    )
    draft_vllm_config.quant_config = draft_quant_config
    return draft_vllm_config


class Qwen4ExpMultiTokenPredictor(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        model_config = vllm_config.model_config
        config: Qwen4ExpTextConfig = model_config.hf_text_config
        self.config = config

        self.vocab_size = config.vocab_size
        self.hc = config.hc_count
        self.n_embd = config.hidden_size
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = getattr(config, "mtp_num_hidden_layers", 1)

        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            config.hidden_size,
        )

        draft_vllm_config = _make_draft_vllm_config(
            vllm_config,
            self.mtp_start_layer_idx,
            self.num_mtp_layers,
        )
        uses_qsa = getattr(config, "indexer_n_heads", None) is not None
        topk_indices_buffer = None
        if uses_qsa:
            topk_indices_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                get_qsa_topk_buffer_width(config),
                dtype=torch.int32,
            )

        self.pre_fc_norm_embedding = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            self.hc * config.hidden_size, eps=config.rms_norm_eps
        )

        with set_current_vllm_config(draft_vllm_config, prefix=prefix):
            self.fc_embedding = ReplicatedLinear(
                config.hidden_size,
                config.hidden_size,
                bias=False,
                return_bias=False,
                quant_config=draft_vllm_config.quant_config,
                prefix=f"{prefix}.fc_embedding",
            )
            self.fc_hidden = ReplicatedLinear(
                config.hidden_size,
                config.hidden_size,
                bias=False,
                return_bias=False,
                quant_config=draft_vllm_config.quant_config,
                prefix=f"{prefix}.fc_hidden",
            )
            layer_type = "qwen_sparse_attention" if uses_qsa else "full_attention"
            self.layers = torch.nn.ModuleList(
                Qwen4ExpDecoderLayer(
                    draft_vllm_config,
                    layer_type=layer_type,
                    prefix=f"{prefix}.layers.{self.mtp_start_layer_idx + idx}",
                    topk_indices_buffer=topk_indices_buffer,
                )
                for idx in range(self.num_mtp_layers)
            )

        self.hyper_connection_mixer = HyperConnection(config, has_inject=False)

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

    def _iter_qsa_attentions(self):
        for layer in self.layers:
            attention = getattr(layer, "self_attn", None)
            if (
                attention is not None
                and getattr(attention, "indexer", None) is not None
            ):
                yield attention

    def set_skip_topk(self, skip: bool) -> None:
        for attention in self._iter_qsa_attentions():
            attention.indexer.skip_topk = skip

    def compact_topk_indices(self, row_indices: torch.Tensor) -> None:
        num_rows = row_indices.numel()
        for attention in self._iter_qsa_attentions():
            buffer = attention.topk_indices_buffer
            selected = buffer.index_select(0, row_indices)
            buffer[:num_rows].copy_(selected)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _fc_stage(
        self,
        inputs_embeds: torch.Tensor,
        wide_hidden: torch.Tensor,
    ) -> torch.Tensor:
        t = wide_hidden.shape[0]
        e = self.fc_embedding(self.pre_fc_norm_embedding(inputs_embeds))
        h_flat = self.pre_fc_norm_hidden(wide_hidden.reshape(t, self.hc * self.n_embd))
        h = self.fc_hidden(h_flat.view(t, self.hc, self.n_embd))
        return e.unsqueeze(-2) + h  # [T, hc, n_embd]

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is None:
                assert input_ids is not None
                inputs_embeds = self.embed_input_ids(input_ids)
            wide_hidden = hidden_states.view(
                hidden_states.shape[0], self.hc, self.n_embd
            )
            residual = self._fc_stage(inputs_embeds, wide_hidden)
            x = residual[:, 0]
        else:
            assert intermediate_tensors is not None
            x = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self.layers[current_step_idx]
        _collapsed, wide_out = mtp_layer(
            hidden_states=x,
            residual=residual,
            positions=positions,
        )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": _collapsed, "residual": wide_out}
            )

        out, _ = self.hyper_connection_mixer.mix(wide_out)
        wide_flat = wide_out.reshape(wide_out.shape[0], self.hc * self.n_embd)
        return out, wide_flat

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = Qwen4ExpModel.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"hyper_connection_mixer.block_inject_weight": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=mapper)
        for mod in self.modules():
            if isinstance(mod, HyperConnection):
                mod.pack_weights()
        return loaded


class Qwen4ExpMTP(nn.Module, Qwen4ExpMixtureOfExperts):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.quant_config = vllm_config.quant_config
        super().__init__()
        self.config = config
        self.model = Qwen4ExpMultiTokenPredictor(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "mtp")
        )

        if config.tie_word_embeddings:
            self.lm_head = self.model.embed_tokens
        else:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
        **kwargs: object,
    ):
        return self.model(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx=spec_step_idx,
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mtp_start = self.model.mtp_start_layer_idx

        def remap_weight_names(weights):
            for name, weight in weights:
                for ckpt_prefix in ("model.language_model.", "language_model."):
                    if name.startswith(ckpt_prefix):
                        name = name.removeprefix(ckpt_prefix)
                        break
                if name.startswith("embed_tokens."):
                    name = f"model.{name}"
                elif name.startswith("model.mtp."):
                    name = name.removeprefix("model.")
                if name.startswith("mtp.shared_head.head."):
                    name = name.replace("mtp.shared_head.head.", "lm_head.", 1)
                elif name.startswith("model.shared_head.head."):
                    name = name.replace("model.shared_head.head.", "lm_head.", 1)
                elif name.startswith("shared_head.head."):
                    name = name.replace("shared_head.head.", "lm_head.", 1)
                elif name.startswith("model.lm_head."):
                    name = name.removeprefix("model.")
                elif name.startswith("mtp."):
                    name = name.replace("mtp.", "model.", 1)
                elif not (
                    name.startswith("model.embed_tokens.")
                    or name.startswith("lm_head.")
                ):
                    continue
                yield name, weight

        mapper = Qwen4ExpModel.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"hyper_connection_mixer.block_inject_weight": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(remap_weight_names(weights), mapper=mapper)
        for mod in self.modules():
            if isinstance(mod, HyperConnection):
                mod.pack_weights()
        return loaded


__all__ = [
    "Qwen4ExpMTP",
    "Qwen4ExpMultiTokenPredictor",
]
