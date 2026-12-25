# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A Megatron-core model under `tracing.record`.

    with tracing.record(world_size=8, device="cuda") as workload, \
            ultrasim.frontend.megatron_adapter(tensor_parallel=4, pipeline_parallel=1,
                                               expert_parallel=8, expert_tensor_parallel=1):
        model = GPTModel(config, spec, ...)
        model(tokens, position_ids, attention_mask)

The model is built inside the block, with `use_cpu_initialization=False` and
`perform_initialization=False`: Megatron allocates on the current CUDA device, so the trace
runs on `device="cuda"`, which needs a CUDA build of torch. The model runs as written, on the
launch's own config; the adapter gives the forward and the backward three things and nothing else:

- Megatron's process groups on the trace's fake process group, and construction that does not fork
  an RNG state it would check by reading a fake tensor, with the CUDA device as the default; an
  identity module's output its own tensor, so torch's module tracker enters the module's
  backward before it leaves it; and TE's cached dummy weight gradients its own, so a trace holds
  none an earlier trace made.
- TE's attention backend selected as on real tensors (the launch's `NVTE_*` variables decide
  it; never flash-attn 3, which the NGC PyTorch container does not carry); its `jit_fuser` regions
  (`fused_operators.regions`) traced eagerly, their operators tagged with the region.
- Uniform routing in the all-to-all token dispatcher (`_uniform_routing`), whose splits are read off
  the routing map's values: each rank routes its tokens × top-k evenly over the experts.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import gc
import importlib
import os
from typing import Iterator

import numpy
import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
from megatron.core.tensor_parallel.random import CudaRNGStatesTracker
from megatron.core.transformer import identity_op, transformer_layer
from megatron.core.transformer.moe import token_dispatcher
from torch._guards import active_fake_mode
from torch._subclasses.fake_tensor import FakeTensor, unset_fake_temporarily
from torch.utils._device import DeviceContext
from torch.utils._python_dispatch import _disable_current_modes

from ultrasim.frontend import tracing
from ultrasim.frontend.memory.tracker import StorageType
from ultrasim.frontend.training.megatron import fused_operators
from ultrasim.frontend.training.megatron.model import megatron_provider
from ultrasim.frontend.training.megatron.ops import OP_NAMESPACE_TO_LIBRARY
from ultrasim.frontend.training.pipeline import (
    Drain,
    PassStart,
    ScheduleEvent,
    StageTrace,
    Transfer,
    TransferWait,
)

# The libraries whose kernels a trace replaces with fakes (`fakify`) are loaded before it begins:
# TE's functions and, through TE, flash-attention's custom ops, and apex's weight-gradient GEMMs,
# which Megatron itself imports only as it builds a layer
for _library in OP_NAMESPACE_TO_LIBRARY.values():
    importlib.import_module(_library)

# Megatron's own, which an installed `PipelinePeer` replaces
_megatron_communicate = P2PCommunicator._communicate


def _patch(stack: contextlib.ExitStack, owner, name: str, value) -> None:
    stack.callback(setattr, owner, name, getattr(owner, name))
    setattr(owner, name, value)


@contextlib.contextmanager
def _no_fork(self, name=None):
    yield


def _construction(stack: contextlib.ExitStack) -> None:
    _patch(stack, CudaRNGStatesTracker, "fork", _no_fork)
    _patch(stack, identity_op.IdentityOp, "forward", _identity_forward)
    layer_call = transformer_layer.TransformerLayer.__call__

    def hidden_states_positional(self, *args, hidden_states=None, **kwargs):
        # The tracker leaves a module's backward on its positional inputs' gradients: a layer called
        # by keyword stays entered to the end of the backward and takes the ops after it (the
        # embedding's).
        if hidden_states is not None:
            args = (hidden_states, *args)
        return layer_call(self, *args, **kwargs)

    _patch(stack, transformer_layer.TransformerLayer, "__call__", hidden_states_positional)


def _real_attention_backend(stack: contextlib.ExitStack) -> None:
    """TE selects its attention backend off the parameters of the call, the tensors' type among
    them, and disables cuDNN fused attention for any type but `torch.Tensor` and `Float8Tensor` (dpa
    utils.py:449): under the fake mode it would reach flash-attn 2 where the real execution reaches
    cuDNN fused attention. The selection runs with a fake tensor's parameters read as a real
    tensor's, so the trace reaches the entry point the launch does.
    """
    from transformer_engine.pytorch.attention.dot_product_attention import utils as dpa_utils

    select = dpa_utils.get_attention_backend

    def as_real(attention_params=None):
        if attention_params is not None and issubclass(attention_params.qkv_type, FakeTensor):
            attention_params = dataclasses.replace(attention_params, qkv_type=torch.Tensor)
        return select(attention_params)

    _patch(stack, dpa_utils, "get_attention_backend", as_real)


def _hide_flash_attention_3(stack: contextlib.ExitStack) -> None:
    """TE selects flash-attn 3 where its package is installed; the real execution's environment, the
    NGC PyTorch container, carries none, so a trace never selects it, whatever the tracing host
    carries."""
    from transformer_engine.pytorch.attention.dot_product_attention import utils as dpa_utils

    _patch(stack, dpa_utils.FlashAttentionUtils, "v3_is_installed", False)


def _fresh_attention_environment(stack: contextlib.ExitStack) -> None:
    """Megatron writes TE's backend variables into the process environment when it builds a model
    and refuses a model of another backend after it (language_module.py:113); a launch's process
    builds one. Each traced model starts from none set, the process's restored on exit."""
    for name in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        value = os.environ.pop(name, None)
        if value is None:
            stack.callback(os.environ.pop, name, None)
        else:
            stack.callback(os.environ.__setitem__, name, value)


def _fresh_dummy_wgrads(stack: contextlib.ExitStack) -> None:
    """TE's `get_dummy_wgrad` keeps one weight-gradient tensor a shape and dtype in its module's
    `_dummy_wgrads`, built on first use. One built under an earlier trace is that trace's fake
    tensor, which this trace's fake mode would copy to a new storage. Each traced model starts from
    none, the process's restored on exit."""
    from transformer_engine.pytorch.module import base

    _patch(stack, base, "_dummy_wgrads", {})


def _fresh_cublas_workspaces(stack: contextlib.ExitStack) -> None:
    """TE's `get_cublas_workspace` caches the buffers its GEMMs work in, built on first use and held
    for the life of the process. Those built under an earlier trace would be missing from this
    trace's memory, so each traced model starts from none, the process's restored on exit."""
    from transformer_engine.pytorch.cpp_extensions import gemm

    build_workspace = gemm.get_cublas_workspace.__wrapped__
    _patch(stack, gemm, "get_cublas_workspace", functools.lru_cache(build_workspace))


def _identity_forward(self, module_input, *args, **kwargs):
    # The tracker leaves a module on its input's gradient and enters it on its output's: on one
    # tensor it would leave first.
    return (
        module_input.view_as(module_input)
        if isinstance(module_input, torch.Tensor)
        else module_input
    )


@contextlib.contextmanager
def _uniform_routing() -> Iterator[None]:
    """`MoEAlltoAllTokenDispatcher.preprocess` run as written (its `sum` and the count all-gather
    recorded), then what it read off the routing map overwritten by uniform routing: the routed
    tokens split over the experts, remainder to the first. The copies of the tokens per local expert
    and the three splits to the host that the dtoh point makes (`maybe_move_tensor_to_cpu`,
    non-blocking) are recorded off what `preprocess` computed; `input_splits`, `output_splits` and
    `output_splits_tp` are then set as host values, which the dtoh point passes through;
    `num_global_tokens_per_local_expert` is set on the device, always, since the fused sort reads it
    there and the fake all-gather writes nothing; tokens per local expert are returned as a real
    host tensor. Restored on exit.
    """
    preprocess = token_dispatcher.MoEAlltoAllTokenDispatcher.preprocess

    def uniform(self, routing_map):
        computed = [preprocess(self, routing_map)]
        if self.ep_size > 1 or self.tp_size > 1:
            computed += [self.input_splits, self.output_splits, self.output_splits_tp]
        for value in computed:
            value.to("cpu", non_blocking=True)
        routed = routing_map.size(0) * self.config.moe_router_topk
        per_expert = numpy.full(self.num_experts, routed // self.num_experts, dtype=numpy.int64)
        per_expert[: routed % self.num_experts] += 1
        first = self.local_expert_indices[0]
        local = per_expert[first : first + self.num_local_experts]
        if self.ep_size > 1 or self.tp_size > 1:
            self.input_splits = per_expert.reshape(self.ep_size, self.num_local_experts).sum(axis=1)
            self.output_splits = numpy.full(self.ep_size, local.sum())
            self.output_splits_tp = numpy.full(self.tp_size, self.ep_size * local.sum())
        # built with the trace's modes off: real tensors, no recorded operation (under the fake mode
        # `from_numpy` lifts to a fake tensor, which `tolist` cannot read)
        with _disable_current_modes():
            counts = torch.from_numpy(numpy.tile(local, (self.tp_size * self.ep_size, 1)))
            self.num_global_tokens_per_local_expert = counts.to(routing_map.device)
            return torch.from_numpy(self.tp_size * self.ep_size * local)

    with contextlib.ExitStack() as stack:
        _patch(stack, token_dispatcher.MoEAlltoAllTokenDispatcher, "preprocess", uniform)
        yield


@contextlib.contextmanager
def megatron_adapter(
    tensor_parallel: int = 1,
    pipeline_parallel: int = 1,
    expert_parallel: int = 1,
    expert_tensor_parallel: int = 1,
) -> Iterator[None]:
    """Megatron's process groups at these sizes, and what its forward needs under the trace; each
    rank sends tokens × top-k ÷ EP to every EP peer.
    """
    if not dist.is_initialized():
        raise RuntimeError(
            "megatron_adapter is entered inside tracing.record, which sets up the process group"
        )
    with contextlib.ExitStack() as stack:
        with unset_fake_temporarily():
            parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=tensor_parallel,
                pipeline_model_parallel_size=pipeline_parallel,
                expert_model_parallel_size=expert_parallel,
                expert_tensor_parallel_size=expert_tensor_parallel,
                create_gloo_process_groups=False,
            )
            stack.callback(parallel_state.destroy_model_parallel)
            model_parallel_cuda_manual_seed(0)
        # what Megatron builds without a device (torch's norm) lands where its own modules do
        stack.enter_context(torch.device("cuda", torch.cuda.current_device()))
        _construction(stack)
        _fresh_attention_environment(stack)
        _fresh_dummy_wgrads(stack)
        _fresh_cublas_workspaces(stack)
        _real_attention_backend(stack)
        _hide_flash_attention_3(stack)
        stack.enter_context(
            tracing.compiled_regions(fused_operators.regions, fused_operators.buffered_regions)
        )
        stack.enter_context(_uniform_routing())
        yield


def _host_calls(stack: contextlib.ExitStack, optimizer) -> None:
    """The optimizer step's host calls whose host time is measured whole, each recorded as a
    `tracing.host_call`: the distributed optimizer's two per-parameter loops (megatron-core 0.16.1
    distrib_optimizer.py:2419, :2475) and each chained optimizer's `FusedAdam.step`."""
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    loops = {
        "_copy_model_grads_to_main_grads": "main_gradient_cast",
        "_copy_main_params_to_model_params": "model_parameter_copy",
    }
    for method, name in loops.items():
        _patch(
            stack,
            DistributedOptimizer,
            method,
            tracing.host_called(name, "megatron", getattr(DistributedOptimizer, method)),
        )
    chained = getattr(optimizer, "chained_optimizers", [optimizer])
    adam = type(chained[0].optimizer)
    _patch(stack, adam, "step", tracing.host_called("fused_adam_call", "megatron", adam.step))


class PendingLaunchWithoutOverlapError(RuntimeError):
    """A collective launch is still pending at the gradient finalize while `overlap_grad_reduce`
    is off: Megatron waits every collective it issues without the option, so a pending launch is
    a recording gap."""


def finalize_model_gradients(model_chunks: list) -> tracing.Trace:
    """Megatron's gradient finalize on `model_chunks` (`finalize_model_grads`, megatron-core 0.16.1
    finalize_model_grads.py:396-443), as a recorded training step runs it.

    Every launch still pending when the finalize begins, under `overlap_grad_reduce` the gradient
    buckets whose reduce backward issued, whose wait is a handle's and leaves no read behind, is
    waited first, in the rank's stream, where the finalize's `finish_grad_sync` waits it. With the
    option off no launch is pending, and one that is raises `PendingLaunchWithoutOverlapError`.
    What the finalize records after that is the `gradient_sync` scope's own graph, and may be
    empty. The warm step runs it as `warm_finalize_model_gradients`, which records nothing."""
    if not any(chunk.ddp_config.overlap_grad_reduce for chunk in model_chunks):
        pending = tracing.pending_launch_labels()
        if pending:
            raise PendingLaunchWithoutOverlapError(
                f"collective launches {', '.join(pending)} are pending at the gradient finalize "
                f"with overlap_grad_reduce off"
            )
    tracing.wait_pending_launches()
    with tracing.scope("gradient_sync") as gradient_sync:
        finalize_model_grads(model_chunks)
    return gradient_sync


def warm_finalize_model_gradients(model_chunks: list) -> None:
    """The warm step's gradient finalize, run where a chunk overlaps its gradient reduces: the
    recorded step is then a micro-batch of a non-first batch, and Megatron's first-batch rule does
    not suppress its bucket reduces (param_and_grad_buffer.py:539-561). With the option off the
    recorded finalize issues and waits the reduce itself, no first-batch rule reaches it, and the
    warm step runs no finalize, which would leave the recorded step the second batch's work and
    move an existing experiment's graph."""
    if any(chunk.ddp_config.overlap_grad_reduce for chunk in model_chunks):
        finalize_model_gradients(model_chunks)


def _build_optimizer(forward, optimizer_options: dict):
    """megatron-core's distributed Adam on the DDP model `forward` (`get_megatron_optimizer`,
    `OptimizerConfig`'s default clip and weight decay, and `optimizer_options`, its fields that
    place the optimizer's state), built inside the trace so TE's FusedAdam binds the fake
    `multi_tensor_adam`, and stepped once and zeroed, unscoped: its state is then resident in the
    micro-batches and a scoped step is a warm one, as in every step of a run but its first."""
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="adam",
            lr=1e-6,
            clip_grad=1.0,
            weight_decay=0.01,
            use_distributed_optimizer=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            **optimizer_options,
        ),
        [forward],
        use_gloo_process_groups=False,
    )
    if optimizer_options:
        # the distributed optimizer builds a second HybridDeviceOptimizer in place of the first,
        # whose fp32 copies stay in reference cycles until Python collects them
        gc.collect()
    optimizer.step()
    optimizer.zero_grad()
    return optimizer


def _mini_batch(forward, optimizer) -> dict:
    """Megatron's train step around its micro-batches (megatron-core 0.16.1 training.py:1612-1619)
    on the traced DDP model and its `optimizer`, each part its own scope:
    `finalize_model_gradients`, `optimizer.step()` and one iteration's gradient zeroing."""
    scopes = {"gradient_sync": finalize_model_gradients([forward])}
    with (
        tracing.scope("optimizer_step") as scopes["optimizer_step"],
        contextlib.ExitStack() as stack,
    ):
        _host_calls(stack, optimizer)
        optimizer.step()
    with tracing.scope("gradient_zeroing") as scopes["gradient_zeroing"]:
        optimizer.zero_grad()
        forward.zero_grad_buffer()
    return scopes


def _set_default_device(device: torch.device) -> torch.device:
    """The default device `megatron_adapter`'s device context gives a tensor built without one set
    to `device` (torch allows one context on the stack); the device it held."""
    from torch.overrides import _get_current_function_mode_stack
    from torch.utils import _device

    context = next(
        mode for mode in _get_current_function_mode_stack() if isinstance(mode, DeviceContext)
    )
    held = context.device
    context.device = _device.CURRENT_DEVICE = device
    return held


@contextlib.contextmanager
def _default_device(device: torch.device) -> Iterator[None]:
    held = _set_default_device(device)
    try:
        yield
    finally:
        _set_default_device(held)


def fake_model_calls(stack: contextlib.ExitStack, forward, fake_mode) -> None:
    """For a step whose code runs with the fake mode off: the model's call (`forward`), Megatron's
    `backward_step` and its `deallocate_output_tensor` run under `fake_mode`, on the model's device,
    until `stack` closes.
    """
    from megatron.core.pipeline_parallel import schedules

    backward_step = schedules.backward_step
    deallocate_output_tensor = schedules.deallocate_output_tensor
    model_device = torch.device("cuda", torch.cuda.current_device())
    model_contexts = []

    def faked_backward_step(*arguments, **keywords):
        with fake_mode, _default_device(model_device):
            return backward_step(*arguments, **keywords)

    def faked_deallocate_output_tensor(*arguments, **keywords):
        with fake_mode, _default_device(model_device):
            return deallocate_output_tensor(*arguments, **keywords)

    def enter_model(*_):
        fake_mode.__enter__()
        model_contexts.append(_set_default_device(model_device))

    def leave_model(*_):
        _set_default_device(model_contexts.pop())
        fake_mode.__exit__(None, None, None)

    _patch(stack, schedules, "backward_step", faked_backward_step)
    _patch(stack, schedules, "deallocate_output_tensor", faked_deallocate_output_tensor)
    stack.callback(forward.register_forward_pre_hook(enter_model).remove)
    stack.callback(forward.register_forward_hook(leave_model, always_call=True).remove)


@dataclasses.dataclass
class PipelinePeer:
    """The traced stage's neighbours. Every tensor one micro-batch sends across a stage boundary is
    the decoder's hidden state, so one shape: a send sets it, a receive reads it."""

    boundary_shape: torch.Size | None = None

    def install(self, stack: contextlib.ExitStack, fake_mode) -> None:
        """Megatron's `P2PCommunicator._communicate` (megatron-core 0.16.1 p2p_communication.py:254)
        with the peer's half replaced until `stack` closes: the receive buffers made as Megatron
        makes them, under `fake_mode` on the model's device; nothing is sent or recorded, since a
        stage's transfers come from its order run (`record_stage_schedule`).
        """
        peer = self
        model_device = torch.device("cuda", torch.cuda.current_device())

        def communicate(
            self,
            *,
            tensor_send_next,
            tensor_send_prev,
            recv_prev,
            recv_next,
            tensor_shape,
            wait_on_reqs=True,
        ):
            for sent in (tensor_send_next, tensor_send_prev):
                if sent is not None:
                    peer.boundary_shape = sent.shape
            # Megatron's buffer requires its gradient; under no_grad an identity's view of it would
            # be a no-grad view of a leaf that requires one, which torch's module tracker refuses,
            # and a forward-only pass has no backward
            requires_grad = torch.is_grad_enabled()
            received = []
            with fake_mode, _default_device(model_device):
                for wanted in (recv_prev, recv_next):
                    buffer = None
                    if wanted:
                        buffer = torch.empty(
                            peer.boundary_shape,
                            requires_grad=requires_grad,
                            dtype=self.config.pipeline_dtype,
                        )
                    received.append(buffer)
            return received[0], received[1], None

        _patch(stack, P2PCommunicator, "_communicate", communicate)


@dataclasses.dataclass(frozen=True)
class _RecordedWork:
    """The work object of the transfer at `transfer_index` of `events`; a wait on it is recorded
    there."""

    events: list[ScheduleEvent]
    transfer_index: int

    def wait(self) -> None:
        self.events.append(TransferWait(self.transfer_index))


def record_stage_schedule(
    forward, provider, rows, boundary_shape: tuple[int, ...], micro_batch_count: int
) -> tuple[ScheduleEvent, ...]:
    """The traced stage's order: Megatron's own schedule run for a training mini-batch of
    `micro_batch_count` micro-batches of `rows` on the DDP model `forward`, its passes, transfers,
    waits and drains recorded in the order it issues them. It runs inside the stage's trace, which
    records none of it, and runs no model code: Megatron's two pass functions return tensors of
    `boundary_shape`, what one micro-batch sends across a stage boundary, and Megatron's
    `_communicate` runs as written, also where a `PipelinePeer` is installed.

    `variable_seq_lengths` is off for the run alone, since with it Megatron reads each receive's
    shape from a tensor that nothing sends. A config with `finalize_model_grads_func` is refused:
    run here, it would take its operations out of the `gradient_sync` recorded after it. Every
    patch is undone on exit."""
    from megatron.core.pipeline_parallel import get_forward_backward_func, schedules

    if provider.finalize_model_grads_func is not None:
        raise ValueError(
            "finalize_model_grads_func is set: the schedule would finalize the gradients in the "
            "order run, before the trace records their sync; leave it unset"
        )
    is_first_stage = parallel_state.is_pipeline_first_stage()
    is_last_stage = parallel_state.is_pipeline_last_stage()
    events: list[ScheduleEvent] = []

    def build_boundary_tensor() -> torch.Tensor:
        return torch.empty(boundary_shape, dtype=provider.pipeline_dtype, device="cuda")

    def start_forward(*_, **__):
        events.append(PassStart(is_backward=False))
        # the last stage's output is its loss; the second value is the micro-batch's token count
        output = torch.zeros((), device="cuda") if is_last_stage else build_boundary_tensor()
        return [output], 0

    def start_backward(*_, **__):
        events.append(PassStart(is_backward=True))
        return [None if is_first_stage else build_boundary_tensor()]

    def record_transfers(point_to_point_ops) -> list[_RecordedWork]:
        works = []
        for op in point_to_point_ops:
            works.append(_RecordedWork(events, len(events)))
            events.append(
                Transfer(
                    is_send=op.op is dist.isend,
                    # a rank's position in the pipeline group is its stage
                    peer_stage=op.group_peer,
                    payload_bytes=op.tensor.numel() * op.tensor.element_size(),
                )
            )
        return works

    with contextlib.ExitStack() as stack:
        stack.enter_context(tracing.unrecorded())
        _patch(stack, P2PCommunicator, "_communicate", _megatron_communicate)
        _patch(stack, schedules, "forward_step", start_forward)
        _patch(stack, schedules, "backward_step", start_backward)
        _patch(stack, dist, "batch_isend_irecv", record_transfers)
        _patch(stack, torch.cuda, "synchronize", lambda *_, **__: events.append(Drain()))
        _patch(stack, provider, "variable_seq_lengths", False)
        get_forward_backward_func()(
            forward_step_func=None,
            data_iterator=iter(()),
            model=[forward],
            num_microbatches=micro_batch_count,
            seq_length=sum(row.tokens for row in rows),
            micro_batch_size=1,
            forward_only=False,
        )
    return tuple(events)


def megatron_pipeline_stages(
    model: dict, parallelism: dict, rows, record, micro_batch_count: int
) -> tuple[StageTrace, ...]:
    """Every pipeline stage of a training mini-batch of `micro_batch_count` micro-batches of `rows`,
    in stage order: its work, `megatron_micro_batch`'s one micro-batch through `record`, and its
    order (`record_stage_schedule`), taken in the same trace. The stages share one `PipelinePeer`,
    whose boundary shape stage 0's send sets for the later stages."""
    peer = PipelinePeer()
    schedules = []

    def record_work_then_order(stack, forward, provider, *arguments) -> None:
        record(stack, forward, provider, *arguments)
        schedules.append(
            record_stage_schedule(forward, provider, rows, peer.boundary_shape, micro_batch_count)
        )

    stages = []
    for stage in range(parallelism["pipeline_parallel"]):
        workload, parameters = megatron_micro_batch(
            model, parallelism, rows, True, record_work_then_order, stage=stage, peer=peer
        )
        stages.append(StageTrace(stage, workload, parameters, schedules[stage]))
    return tuple(stages)


def megatron_stage_micro_batches(
    model: dict,
    parallelism: dict,
    rows,
    train: bool,
    record,
    optimizer_options: dict,
    micro_batch_count: int,
) -> list[tracing.Trace]:
    """`megatron_micro_batch`'s workload at stage 0 and, at pipeline parallel > 1, at the last
    stage, the two sharing one `PipelinePeer`, each on Megatron's schedule of `micro_batch_count`
    micro-batches. A middle stage holds no more than stage 0 under the even split: fewer
    micro-batches in flight and no embedding."""
    pipeline_parallel = parallelism.get("pipeline_parallel", 1)
    # one more than a pipeline has in flight repeats what the schedule holds, and with no pipeline
    # none is in flight
    traced_count = 1 if pipeline_parallel == 1 else min(micro_batch_count, pipeline_parallel + 1)
    peer = PipelinePeer()
    return [
        megatron_micro_batch(
            model,
            parallelism,
            rows,
            train,
            record,
            optimizer_options,
            traced_count,
            stage=stage,
            peer=peer,
        )[0]
        for stage in dict.fromkeys((0, pipeline_parallel - 1))
    ]


def megatron_micro_batch(
    model: dict,
    parallelism: dict,
    rows,
    train: bool,
    record,
    optimizer_options: dict | None = None,
    micro_batch_count: int = 1,
    *,
    stage: int = 0,
    peer: PipelinePeer | None = None,
):
    """One micro-batch of `rows` (`batch.Row`, a prompt and a response each) on Megatron-core's
    TransformerEngine-spec GPTModel, traced as pipeline stage `stage`'s first rank under
    `tracing.record` with `megatron_adapter`: a forward without saving (a log-prob forward) or, with
    `train`, a forward and its loss's backward (an update, one forward a micro-batch). `model` is
    the Hugging Face config and its overrides, built by `model.megatron_provider`; its recompute
    fields (`model.recompute_fields`) run Megatron's checkpoint as the launch does — the backward
    re-runs each chunk's forward, recorded `backward=True` under its layer. A sliding window runs
    as Megatron lays it out (`window_attn_skip_freq`); a softmax other than vanilla and tied
    embeddings across pipeline stages are refused. Returns the workload and the rank's expert and
    dense parameters, its gradient buffers' padded elements (`gradient_elements`) and its
    parameter tensors (`tensors`). With `train` the model has its optimizer (`_build_optimizer` at
    `optimizer_options`), whose state is resident in the micro-batches, and `workload.scopes` holds
    the mini-batch's parts (`_mini_batch`), so `workload.peak_memory` is a training step's; without,
    it is the forward's alone. At
    pipeline parallel > 1 the stage holds its `num_layers ÷ PP` layers, the embedding at stage 0
    only and the output layer at the last only, and runs `micro_batch_count` micro-batches of
    `rows` on Megatron's 1F1B schedule with `peer` (a new `PipelinePeer` when none) as its
    neighbours; virtual stages move layers between chunks, not the stage's count. The micro-batch is
    the framework's step, `record(stack, forward, provider, rows, train, warm, fake_mode,
    micro_batch_count)` (a module-level function: the spawned tracer receives it by reference) on
    the DDP model, its patches on `stack` until the trace ends, with `warm`, as here, an unrecorded
    micro-batch first: what the first one leaves to every later one (TE's dummy weight gradients
    among it) is live in the recorded one.
    """
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig

    import ultrasim

    provider = megatron_provider(model, parallelism)
    if provider.softmax_type != "vanilla":
        # TE's FlashAttention runs the vanilla softmax only, and its other backends refuse a
        # softmax with sinks on the packed (thd) micro-batch (dpa utils.py's softmax type filter)
        raise ValueError(
            f"softmax_type {provider.softmax_type}: no TE attention backend runs it on the packed "
            f"micro-batch; the training trace carries the vanilla softmax only"
        )
    pipeline_parallel = parallelism.get("pipeline_parallel", 1)
    if provider.share_embeddings_and_output_weights and pipeline_parallel > 1:
        raise ValueError(
            f"tied embeddings at pipeline_model_parallel_size {pipeline_parallel}: the embedding "
            f"group's "
            f"all-reduce is not traced"
        )
    tensor_parallel = parallelism["tensor_parallel"]
    expert_parallel = parallelism["expert_parallel"]
    expert_tensor_parallel = parallelism["expert_tensor_parallel"]
    # Megatron's rank order (`tp-cp-ep-dp-pp`) puts the pipeline outermost
    rank = stage * parallelism["world_size"] // pipeline_parallel
    with (
        tracing.record(
            world_size=parallelism["world_size"],
            rank=rank,
            device="cuda",
        ) as workload,
        ultrasim.frontend.megatron_adapter(
            tensor_parallel,
            pipeline_parallel,
            expert_parallel,
            expert_tensor_parallel,
        ),
        contextlib.ExitStack() as engine_patches,
    ):
        gpt = provider.provide(pre_process=stage == 0, post_process=stage == pipeline_parallel - 1)
        # as the real execution does: `gradient_accumulation_fusion` writes each gradient into DDP's
        # `main_grad`
        forward = DistributedDataParallel(
            provider,
            DistributedDataParallelConfig(
                use_distributed_optimizer=True,
                grad_reduce_in_fp32=parallelism.get("grad_reduce_in_fp32", False),
                overlap_grad_reduce=parallelism.get("overlap_grad_reduce", False),
                bucket_size=parallelism.get("gradient_bucket_element_count"),
            ),
            gpt,
        )
        if forward.ddp_config.overlap_grad_reduce:
            # as Megatron-LM's train step does: a micro-batch but the last issues no gradient bucket
            provider.no_sync_func = forward.no_sync
        # no torch fact tells that these buffers hold gradients
        for buffer in (*forward.buffers, *forward.expert_parallel_buffers):
            tracing.track_as(StorageType.GRADIENT, buffer.grad_data)
        if train:
            optimizer = _build_optimizer(forward, optimizer_options or {})
        fake_mode = active_fake_mode()
        (peer or PipelinePeer()).install(engine_patches, fake_mode)
        with tracing.part_peak() as read_peak_memory:
            record(
                engine_patches, forward, provider, rows, train, True, fake_mode, micro_batch_count
            )
        workload.live_end_bytes = tracing.live_bytes()
        if train:
            workload.scopes = _mini_batch(forward, optimizer)
    if not train:
        # a forward pass runs on a model that an update built: the build is no part of it
        workload.peak_memory = read_peak_memory()
    from ultrasim.frontend.training.megatron.engine import ddp_buffers, gradient_buffer_elements

    parameters = {"expert": 0, "dense": 0}
    numels = {"expert": [], "dense": []}
    for name, parameter in gpt.named_parameters():
        kind = "expert" if ".experts." in name else "dense"
        parameters[kind] += parameter.numel()
        numels[kind].append(parameter.numel())
    world_size = parallelism["world_size"]
    dense_data_parallel = world_size // (tensor_parallel * pipeline_parallel)
    expert_data_parallel = world_size // (
        expert_parallel * expert_tensor_parallel * pipeline_parallel
    )
    if ddp_buffers(model, parallelism) == 2:
        parameters["gradient_elements"] = gradient_buffer_elements(
            numels["dense"], dense_data_parallel
        ) + gradient_buffer_elements(numels["expert"], expert_data_parallel)
    else:
        parameters["gradient_elements"] = gradient_buffer_elements(
            numels["dense"] + numels["expert"], dense_data_parallel
        )
    parameters["tensors"] = len(numels["dense"]) + len(numels["expert"])
    return workload, parameters
