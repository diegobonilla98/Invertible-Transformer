import threading

import torch
from torch import nn


def _signature(state):
    return tuple(state.shape), state.stride(), state.dtype, state.device


def _fingerprint(module):
    return tuple((id(item), item.data_ptr(), item.requires_grad) for item in (*module.parameters(), *module.buffers()))


def _for_copy(value, destination):
    if value is None:
        destination.zero_()
    else:
        destination.copy_(value)


def _differential(function, state, parameters, grad_state, grad_det, create_graph):
    arguments = (state, *parameters)
    sources = tuple(item for item in arguments if item.requires_grad)
    values, logdet = function(state)
    if not sources:
        return (None,) * len(arguments)
    outputs = [(item, grad) for item, grad in ((values, grad_state), (logdet, grad_det))
               if item.requires_grad and grad is not None]
    if not outputs:
        return (None,) * len(arguments)
    derivatives = iter(torch.autograd.grad(tuple(item for item, _ in outputs), sources,
                                           tuple(grad for _, grad in outputs), create_graph=create_graph,
                                           allow_unused=True))
    return tuple(next(derivatives) if item.requires_grad else None for item in arguments)


class _PhaseGraphDirection:
    def __init__(self, module, function, template, capture_backward, backward_outputs, warmup_steps):
        self.module, self.function = module, function
        self.template_signature = _signature(template)
        self.tensor_fingerprint = _fingerprint(module)
        self.train_mode = module.training
        self.replay_stream = torch.cuda.current_stream(template.device)
        self.lock = threading.Lock()
        self.parameters = tuple(module.parameters())
        self.backward_outputs = backward_outputs
        self.state = template.detach().clone()
        self.graph = torch.cuda.CUDAGraph()
        self.backward_graph = None
        stream = torch.cuda.Stream(device=template.device)
        stream.wait_stream(self.replay_stream)
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(warmup_steps):
                function(self.state)
        self.replay_stream.wait_stream(stream)
        with torch.no_grad(), torch.cuda.graph(self.graph, stream=stream):
            self.values = function(self.state)
        if capture_backward:
            self._prepare_vjp(stream, warmup_steps)
        self.replay_stream.synchronize()

    def _prepare_vjp(self, stream, warmup_steps):
        self.vjp_input = self.state.detach().clone().requires_grad_(True)
        self.vjp_cotangents = tuple(torch.ones_like(value) if selected else None
                                    for value, selected in zip(self.values, self.backward_outputs))
        stream.wait_stream(self.replay_stream)
        with torch.enable_grad(), torch.cuda.stream(stream):
            for _ in range(warmup_steps):
                _differential(self.function, self.vjp_input, self.parameters, *self.vjp_cotangents, False)
        self.replay_stream.wait_stream(stream)
        self.backward_graph = torch.cuda.CUDAGraph()
        with torch.enable_grad(), torch.cuda.graph(self.backward_graph, stream=stream):
            self.vjp_values = _differential(self.function, self.vjp_input, self.parameters, *self.vjp_cotangents, False)

    def accepts(self, state):
        return (state.is_cuda and _signature(state) == self.template_signature and self.module.training == self.train_mode
                and not torch.is_autocast_enabled("cuda") and torch.cuda.current_stream(state.device) == self.replay_stream
                and _fingerprint(self.module) == self.tensor_fingerprint)

    def evaluate(self, state):
        with self.lock, torch.no_grad():
            self.state.copy_(state)
            self.graph.replay()
            return tuple(value.clone() for value in self.values)

    def derivative(self, state, grad_state, grad_det):
        if _fingerprint(self.module) != self.tensor_fingerprint:
            raise RuntimeError("model tensor storage changed between captured forward and backward")
        differentiating = torch.is_grad_enabled()
        active = (grad_state is not None, grad_det is not None)
        if differentiating or active != self.backward_outputs or not self.accepts(state):
            with torch.enable_grad(), torch.autocast(device_type="cuda", enabled=False):
                return _differential(self.function, state, self.parameters, grad_state, grad_det, differentiating)
        with self.lock, torch.no_grad():
            self.vjp_input.copy_(state)
            for cotangent, static in zip((grad_state, grad_det), self.vjp_cotangents):
                if static is not None:
                    _for_copy(cotangent, static)
            self.backward_graph.replay()
            return tuple(value.clone() if value is not None else None for value in self.vjp_values)


class _PhaseGraphAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, state, *parameters):
        ctx.plan = plan
        ctx.save_for_backward(state, *parameters)
        ctx.set_materialize_grads(False)
        return plan.evaluate(state)

    @staticmethod
    def backward(ctx, grad_state, grad_det):
        state = ctx.saved_tensors[0]
        derivatives = ctx.plan.derivative(state, grad_state, grad_det)
        return None, *(value if needed else None for value, needed in zip(derivatives, ctx.needs_input_grad[1:]))


class CapturedPhaseGraph(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self._plans = {}

    def prepare(self, template, *, capture_backward=False, backward_outputs="both", warmup_steps=3):
        if (not template.is_cuda or not template.is_floating_point() or not template.is_contiguous()
                or torch.is_autocast_enabled("cuda") or torch.is_inference_mode_enabled()):
            raise ValueError("use a contiguous floating CUDA template outside autocast and inference mode")
        if warmup_steps < 1:
            raise ValueError("use at least one warm-up step")
        active_cotangents = {"both": (True, True), "state": (True, False), "logdet": (False, True)}
        if backward_outputs not in active_cotangents:
            raise ValueError("choose both, state, or logdet for backward outputs")
        requested = active_cotangents[backward_outputs]
        self._plans = {direction: _PhaseGraphDirection(self.module, function, template, capture_backward, requested, warmup_steps)
                       for direction, function in ((1, self.module), (-1, self.module.inverse))}
        return self

    def release(self):
        self._plans.clear()

    def _transform(self, state, direction):
        function = self.module if direction == 1 else self.module.inverse
        plan = self._plans.get(direction)
        if plan is None or not plan.accepts(state):
            return function(state)
        parameters = plan.parameters
        differentiable = torch.is_grad_enabled() and (state.requires_grad or any(item.requires_grad for item in parameters))
        if not differentiable:
            return plan.evaluate(state)
        if plan.backward_graph is None:
            return function(state)
        return _PhaseGraphAutograd.apply(plan, state, *parameters)

    def forward(self, state):
        return self._transform(state, 1)

    def inverse(self, outputs):
        return self._transform(outputs, -1)
