import time

import torch

from src.evaluators.synthetic import gaussian_log_density


def flow_objective(model, inputs, dimension):
    transformed, logdet = model(inputs)
    return -(gaussian_log_density(transformed) + logdet).mean() / dimension


def apply_training_update(model, optimizer, inputs, dimension):
    loss = flow_objective(model, inputs, dimension)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 8)
    optimizer.step()
    return loss.detach()


class CapturedFlowUpdate:
    def __init__(self, model, template, lr, weight_decay, dimension):
        if not template.is_cuda:
            raise ValueError("fixed-shape training capture requires CUDA inputs")
        torch.cuda.synchronize(template.device)
        started = time.perf_counter()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, capturable=True)
        inputs = template.detach().clone()
        snapshots = [parameter.detach().clone() for parameter in model.parameters()]
        stream = torch.cuda.Stream(device=template.device)
        current = torch.cuda.current_stream(template.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                apply_training_update(model, optimizer, inputs, dimension)
        current.wait_stream(stream)
        with torch.no_grad():
            for parameter, initial in zip(model.parameters(), snapshots):
                parameter.copy_(initial)
            for state in optimizer.state.values():
                for tensor in state.values():
                    tensor.zero_()
        optimizer.zero_grad(set_to_none=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.loss = apply_training_update(model, optimizer, inputs, dimension)
        self.inputs = inputs
        self.optimizer = optimizer
        torch.cuda.synchronize(template.device)
        self.setup_seconds = time.perf_counter() - started

    def __call__(self, x):
        self.inputs.copy_(x)
        self.graph.replay()
        return self.loss
