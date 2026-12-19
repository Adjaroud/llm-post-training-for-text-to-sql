"""Memory-measured PyTorch/PEFT LoRA on the local, frozen Qwen checkpoint."""
import hashlib
import math
import time
from collections import Counter

from sqlforge.sprint02_m0 import CudaModel, DEVICE, REPOSITORY, REVISION
from sqlforge.sprint03a_data import batch, shifted_positions

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
LORA = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "bias": "none",
        "target_modules": list(TARGETS), "task_type": "CAUSAL_LM"}
OPTIMIZER = {"lr": 2e-4, "weight_decay": 0.0, "max_grad_norm": 1.0, "scaler_init": 128.0}
RESERVED_CAP = int(3.5 * 1024**3)
FREE_FLOOR = 256 * 1024**2


def stream_digest(parameters):
    digest = hashlib.sha256()
    for name, parameter in parameters:
        digest.update((name + str(list(parameter.shape)) + str(parameter.dtype)).encode())
        flat = parameter.detach().reshape(-1)
        stride = max(1, (4 * 1024**2) // parameter.element_size())
        for start in range(0, flat.numel(), stride):
            small = flat[start:start+stride].cpu().contiguous()
            digest.update(memoryview(small.numpy()).cast("B"))
    return digest.hexdigest()


def lora_config():
    from peft import LoraConfig
    return LoraConfig(**LORA)


def ce_sum(logits, targets):
    from torch.nn import functional as F
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), reduction="sum")


def assistant_loss(model, item, cap, device):
    import torch
    prepared = batch([item], cap)
    positions, target = zip(*shifted_positions(prepared.pop("labels")[0]), strict=True)
    tensor_inputs = {name: torch.tensor(value, dtype=torch.long, device=device) for name, value in prepared.items()}
    preds = model(
        **tensor_inputs, logits_to_keep=torch.tensor(positions, dtype=torch.long, device=device), use_cache=False,
    ).logits
    if preds.shape[:2] != (1, item.supervised_tokens):
        raise ValueError("Qwen returned unexpected supervised positions")
    target_tensor = torch.tensor(target, dtype=torch.long, device=device)
    result = ce_sum(preds, target_tensor)
    return result, {"shape": list(preds.shape), "dtype": str(preds.dtype),
                    "selective_logits_bytes": preds.numel()*preds.element_size(),
                    "dense_logits_equivalent_bytes": len(item.ids)*preds.shape[-1]*preds.element_size()}


class LoRAPilot:
    def __init__(self):
        from peft import get_peft_model
        import psutil
        self.driver = CudaModel()
        self.torch = self.driver.torch
        self.ps = psutil.Process()
        self.base = self.driver.model
        # Training-mode Hub kernel resolution is incompatible with this offline run.
        # The local PyTorch implementations keep the same Qwen architecture and SDPA.
        for module in self.base.modules():
            if hasattr(module, "set_use_kernels"):
                module.set_use_kernels(False)
        self.expected_modules = {
            name for name, _ in self.base.named_modules()
            if name.split(".")[-1] in TARGETS and ".self_attn." in name
        }
        counts = Counter(name.split(".")[-1] for name in self.expected_modules)
        if counts != {key: self.base.config.num_hidden_layers for key in TARGETS}:
            raise ValueError("Unexpected attention projection coverage")
        self._wrap = get_peft_model

    def parameters(self, *, adapter):
        return [
            (name, value) for name, value in self.model.named_parameters()
            if (".lora_A." in name or ".lora_B." in name) == adapter
        ]

    def wrap(self):
        self.model = self._wrap(self.base, lora_config(), autocast_adapter_dtype=True)
        self.model.eval()
        self.driver.model = self.model
        self.adapter = self.parameters(adapter=True)
        self.frozen = self.parameters(adapter=False)
        if any(p.requires_grad or p.dtype != self.torch.float16 for _, p in self.frozen):
            raise ValueError("M0 base was not frozen in FP16")
        if not self.adapter or any(not p.requires_grad or p.dtype != self.torch.float32 for _, p in self.adapter):
            raise ValueError("Unexpected adapter trainability or dtype")
        installed = {
            name.removeprefix("base_model.model.")
            for name, value in self.model.named_modules() if hasattr(value, "lora_A")
        }
        if installed != self.expected_modules:
            raise ValueError("Adapter projection coverage differs from the base attention projections")
        if any(self.torch.count_nonzero(p).item() for name, p in self.adapter if ".lora_B." in name):
            raise ValueError("LoRA B is not initially zero")
        return self.parameter_info()

    def parameter_info(self):
        base_count = sum(p.numel() for _, p in self.frozen)
        adapter_count = sum(p.numel() for _, p in self.adapter)
        return {
            "base_count": base_count, "trainable": adapter_count, "ratio": adapter_count / (base_count + adapter_count),
            "base_dtype": str(self.frozen[0][1].dtype), "adapter_dtype": str(self.adapter[0][1].dtype),
            "base_tensor_bytes": sum(p.numel()*p.element_size() for _, p in self.frozen),
            "adapter_tensor_bytes": sum(p.numel()*p.element_size() for _, p in self.adapter),
            "modules": sorted(self.expected_modules),
            "shapes_per_projection": {
                name: list(next(p.shape for n,p in self.frozen if f".{name}.base_layer.weight" in n))
                for name in TARGETS
            },
        }

    def snapshot_prompt(self, example, schema):
        import torch
        encoded = self.driver.encode(example, schema)
        gpu = {k: v.to(DEVICE) for k, v in encoded.items()}
        with torch.inference_mode():
            return self.driver.model(**gpu, logits_to_keep=1, use_cache=False).logits.detach().cpu()

    def greedy(self, example, schema):
        output, exhausted, _ = self.driver.generate(self.driver.encode(example, schema))
        return (output, exhausted)

    def compare_zero(self, selected):
        raw = [(self.snapshot_prompt(row, schema), self.greedy(row, schema)) for row, schema in selected]
        info = self.wrap()
        cases = []
        for (row, schema), (base_logits, base_greedy) in zip(selected, raw, strict=True):
            actual = self.snapshot_prompt(row, schema)
            maximum = (actual.float()-base_logits.float()).abs().max().item()
            same_greedy = self.greedy(row, schema) == base_greedy
            if not self.torch.equal(actual, base_logits) or not same_greedy:
                raise ValueError("Zero-update adapter failed exact M0 eval equivalence")
            cases.append({**row.identity(), "equal_logits": True, "max_abs_diff": maximum,
                          "equal_greedy_decoded": same_greedy})
        return {"parameters": info, "initialization": "PEFT defaults, A Kaiming uniform and B zero",
                "comparison_tolerance": "exact equality of last-position FP16 logits on the same backend",
                "cases": cases}

    def setup_training(self):
        torch = self.torch
        self.model.config.use_cache = False
        self.base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        self.optimizer = torch.optim.AdamW(
            [p for _, p in self.adapter], lr=OPTIMIZER["lr"], weight_decay=OPTIMIZER["weight_decay"], foreach=False,
        )
        self.scaler = torch.amp.GradScaler("cuda", init_scale=OPTIMIZER["scaler_init"])

    def check_native_loss(self, item, cap):
        torch = self.torch
        prepared = batch([item], cap)
        tensors = {key: torch.tensor(value, dtype=torch.long, device=DEVICE) for key,value in prepared.items()}
        self.model.eval()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            native = self.model(**tensors, use_cache=False).loss
            sparse, info = assistant_loss(self.model, item, cap, DEVICE)
        error = abs(native.item() - sparse.item()/item.supervised_tokens)
        if error > 0.002:
            raise ValueError("Sparse shifted loss differs from native Qwen loss")
        return {"native_ce": native.item(), "sparse_ce": sparse.item()/item.supervised_tokens,
                "absolute_error": error, "atol": 0.002, "native_comparison_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "logits": info}

    def sample(self):
        self.torch.cuda.synchronize()
        return {"gpu_free_bytes": self.torch.cuda.mem_get_info()[0], "rss_bytes": self.ps.memory_info().rss}

    def measure_loss(self, items, cap):
        self.model.eval()
        loss, count = 0.0, 0
        with self.torch.no_grad():
            for item in items:
                value, _ = assistant_loss(self.model, item, cap, DEVICE)
                loss += value.item()
                count += item.supervised_tokens
        return {"assistant_ce": loss/count, "assistant_tokens": count, "examples": len(items)}

    def step(self, items, cap, deadline):
        torch = self.torch
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        samples = [self.sample()]
        total = sum(item.supervised_tokens for item in items)
        loss = 0.0
        max_logits = {}
        factor = self.scaler.get_scale()
        for item in items:
            if time.time() >= deadline:
                raise TimeoutError("Pilot time budget reached before an update")
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                value, logits = assistant_loss(self.model, item, cap, DEVICE)
            samples.append(self.sample())
            n = value.detach().item()
            if not math.isfinite(n):
                raise FloatingPointError("Nonfinite assistant loss")
            self.scaler.scale(value/total).backward()
            del value
            samples.append(self.sample())
            loss += n
            if logits["selective_logits_bytes"] > max_logits.get("selective_logits_bytes", 0):
                max_logits = logits
        if any(p.grad is not None for _, p in self.frozen):
            raise ValueError("Frozen base received gradients")
        if any(p.grad is None for _, p in self.adapter):
            raise ValueError("LoRA parameters missed backward")
        self.scaler.unscale_(self.optimizer)
        grads = {
            part: torch.nn.utils.get_total_norm([p.grad for name,p in self.adapter if f".lora_{part}." in name]).item()
            for part in ("A", "B")
        }
        norm = torch.nn.utils.clip_grad_norm_(
            [p for _,p in self.adapter], OPTIMIZER["max_grad_norm"], error_if_nonfinite=True,
        ).item()
        if not math.isfinite(norm) or norm == 0:
            raise FloatingPointError("Missing or nonfinite LoRA gradient")
        self.scaler.step(self.optimizer)
        self.scaler.update()
        samples.append(self.sample())
        skipped = self.scaler.get_scale() < factor
        return {
            "assistant_ce": loss/total, "assistant_tokens": total, "examples": len(items), "grad_norm_unscaled": norm,
            "lora_factor_grad_norms_unscaled": grads, "scaler_before": factor, "scaler_after": self.scaler.get_scale(),
            "skipped": skipped, "lr": OPTIMIZER["lr"], "elapsed_seconds": time.perf_counter()-start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "min_sampled_gpu_free_bytes": min(x["gpu_free_bytes"] for x in samples),
            "max_sampled_rss_bytes": max(x["rss_bytes"] for x in samples), "samples": len(samples),
            "before": samples[0], "after": samples[-1], "logits_max": max_logits,
        }

    def eval_for_generation(self):
        self.model.eval()
        self.base.activation_checkpointing_disable()

    def save_adapter(self, path):
        path.mkdir(parents=True, exist_ok=False)
        config = self.model.peft_config["default"]
        config.base_model_name_or_path = REPOSITORY
        config.revision = REVISION
        self.model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
        if not (path/"adapter_model.safetensors").is_file() or any(
            p.is_file() and p.suffix in {".pt", ".bin"} for p in path.iterdir()
        ):
            raise ValueError("Unexpected saving format")
