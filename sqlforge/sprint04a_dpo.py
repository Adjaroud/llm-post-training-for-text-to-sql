"""Exact pair-weighted DPO with a single frozen Qwen base and a cached M1 reference."""
import math
import time
from statistics import mean

from sqlforge.sprint02_m0 import DEVICE
from sqlforge.sprint03a_engine import FREE_FLOOR, RESERVED_CAP, TARGETS, LoRAPilot, assistant_loss, stream_digest
from sqlforge.sprint03b_data import BASE_TENSORS, deterministic_training
from sqlforge.sprint04a_data import CAP, M1_TENSORS, PREV

BETA = 0.1
LR = 5e-5
ACCUM = 4
SCALER = 128.0
PARITY_ATOL = 0.002


def dpo_loss(chosen,rejected,ref_chosen,ref_rejected,beta=BETA):
    from torch.nn import functional as F
    z = beta*((chosen.float()-rejected.float())-(ref_chosen.detach().float()-ref_rejected.detach().float()))
    return -F.logsigmoid(z),z


def branch_coefficient(z,beta=BETA):
    """Derivative of -logsigmoid(z) w.r.t. the positive log probability."""
    import torch
    return -beta*torch.sigmoid(-z.detach())


def summary(rows):
    return {
        **{key:mean(row[key] for row in rows) for key in
           ("loss","z","policy_chosen","policy_rejected","ref_chosen","ref_rejected","policy_margin","ref_margin")},
        "pair_count":len(rows),"preferences":sum(row["z"]>0 for row in rows),
        "ties":sum(row["z"]==0 for row in rows),"preference_accuracy":sum(row["z"]>0 for row in rows)/len(rows),
    }


def memory_ok(row):
    return (not row["skipped"] and row["peak_reserved_bytes"]<=RESERVED_CAP
            and row["min_sampled_gpu_free_bytes"]>=FREE_FLOOR)


class DPOEngine:
    def __init__(self, *, trainable, adapter_path=None):
        deterministic_training()
        from peft import PeftModel
        import torch
        self.runner = LoRAPilot()
        self.torch = torch
        self.driver = self.runner.driver
        self.base = self.runner.base
        self.model = PeftModel.from_pretrained(
            self.base, adapter_path or PREV/"m1-adapter.local", is_trainable=trainable,
            local_files_only=True, autocast_adapter_dtype=True,
        )
        self.runner.model = self.driver.model = self.model
        lora = self.model.peft_config["default"]
        if (lora.r,lora.lora_alpha,set(lora.target_modules))!=(8,16,set(TARGETS)):
            raise ValueError("Unexpected M1 LoRA architecture")
        self.adapter = self.runner.parameters(adapter=True)
        self.frozen = self.runner.parameters(adapter=False)
        if sum(parameter.numel() for _,parameter in self.adapter)!=1081344:
            raise ValueError("M1 LoRA parameter count changed")
        if sum(parameter.numel() for _,parameter in self.frozen)!=494032768:
            raise ValueError("Qwen base parameter count changed")
        if any(parameter.requires_grad!=trainable or parameter.dtype!=torch.float32 or parameter.device.type!="cuda"
               for _,parameter in self.adapter):
            raise ValueError("Unexpected LoRA dtype or trainability")
        if any(parameter.requires_grad or parameter.dtype!=torch.float16 for _,parameter in self.frozen):
            raise ValueError("Unexpected frozen base dtype or trainability")
        self.dropout_disabled = 0
        for module in self.model.modules():
            if isinstance(module,torch.nn.Dropout):
                self.dropout_disabled += bool(module.p)
                module.p = 0.0
        if (self.base.config._attn_implementation!="sdpa" or self.base.config.attention_dropout
                or any(getattr(m,"use_kernels",False) for m in self.model.modules())):
            raise ValueError("Unexpected attention dropout or optional Hub kernel")
        self.model.eval()
        self.model.config.use_cache = False
        self.base_before = stream_digest(self.frozen)
        self.adapter_before = stream_digest(self.adapter)
        if self.base_before!=BASE_TENSORS or (adapter_path is None and self.adapter_before!=M1_TENSORS):
            raise ValueError("Reference or initial policy is not the committed M1 on the frozen Qwen base")
        if trainable:
            self.base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant":False})
            self.optimizer = torch.optim.AdamW([p for _,p in self.adapter],lr=LR,weight_decay=0.0,foreach=False)
            self.scaler = torch.amp.GradScaler("cuda",init_scale=SCALER)
        self.trainable = trainable

    def logp(self,item):
        with self.torch.autocast(device_type="cuda",dtype=self.torch.float16):
            ce, trace = assistant_loss(self.model,item,CAP,DEVICE)
        return -ce.float(),trace

    def inference_logps(self,good,bad,*,training_mode=False):
        self.model.train(training_mode)
        with self.torch.no_grad():
            chosen,_ = self.logp(good)
            rejected,_ = self.logp(bad)
        return chosen.item(),rejected.item()

    def device_ref(self,pair):
        return tuple(self.torch.tensor(pair[k],dtype=self.torch.float32,device=DEVICE) for k in ("ref_chosen","ref_rejected"))

    def prove_unchanged(self):
        if stream_digest(self.frozen)!=self.base_before or any(p.grad is not None for _,p in self.frozen):
            raise ValueError("Frozen base changed")
        if not self.trainable and (stream_digest(self.adapter)!=self.adapter_before
                                   or any(p.grad is not None for _,p in self.adapter)):
            raise ValueError("Reference adapter changed")

    def pair_numbers(self,chosen,rejected,reference,loss,z):
        a,b = reference["ref_chosen"],reference["ref_rejected"]
        return {"policy_chosen":chosen,"policy_rejected":rejected,"ref_chosen":a,"ref_rejected":b,
                "policy_margin":chosen-rejected,"ref_margin":a-b,"loss":loss,"z":z}

    def compare_cached(self,items):
        checks = []
        for item,good,bad,reference in items:
            direct_plus,direct_minus = self.inference_logps(good,bad,training_mode=self.trainable)
            a,b = self.device_ref(reference)
            plus = self.torch.tensor(direct_plus,dtype=self.torch.float32,device=DEVICE)
            minus = self.torch.tensor(direct_minus,dtype=self.torch.float32,device=DEVICE)
            loss,z = dpo_loss(plus,minus,a,b)
            diff = max(abs(direct_plus-a.item()),abs(direct_minus-b.item()))
            if not math.isfinite(diff) or diff>PARITY_ATOL or abs(loss.item()-math.log(2))>PARITY_ATOL:
                raise ValueError("Initial direct M1 sum, cached reference, or ln2 parity differs")
            checks.append({"pair_id":item["pair_id"],"max_abs_logp_diff":diff,"loss":loss.item(),"z":z.item(),
                           "tolerance_nats":PARITY_ATOL,"exact":diff==0})
        return checks

    def eval_diagnostics(self,items):
        collected = []
        for item,good,bad,reference in items:
            p,q = self.inference_logps(good,bad)
            raw = reference["ref_chosen"]-reference["ref_rejected"]
            z = BETA*((p-q)-raw)
            loss = math.log1p(math.exp(-abs(z)))+max(-z,0.0)
            collected.append({"pair_id":item["pair_id"],**self.pair_numbers(p,q,reference,loss,z)})
        return {"aggregate":summary(collected),"pairs":collected}

    def step(self,items,method,deadline):
        torch = self.torch
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        samples = [self.runner.sample()]
        num = len(items)
        observations = []
        label_count = token_count = peak_logit_payload = 0
        scale = self.scaler.get_scale()
        for _,good,bad,ref in items:
            if time.time()>=deadline:
                raise TimeoutError("Pilot budget exhausted")
            a,b = self.device_ref(ref)
            if method=="two_graphs":
                chosen,c = self.logp(good)
                rejected,r = self.logp(bad)
                loss,z = dpo_loss(chosen,rejected,a,b)
                samples.append(self.runner.sample())
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Nonfinite DPO loss")
                self.scaler.scale(loss/num).backward()
            elif method=="sequential_exact":
                with torch.no_grad():
                    chosen,c = self.logp(good)
                    rejected,r = self.logp(bad)
                    loss,z = dpo_loss(chosen,rejected,a,b)
                    coefficient = branch_coefficient(z)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Nonfinite DPO loss")
                branch,_ = self.logp(good)
                samples.append(self.runner.sample())
                self.scaler.scale(coefficient*branch/num).backward()
                del branch
                branch,_ = self.logp(bad)
                samples.append(self.runner.sample())
                self.scaler.scale(-coefficient*branch/num).backward()
                del branch
            else:
                raise ValueError("Unknown frozen DPO gradient rule")
            samples.append(self.runner.sample())
            observations.append(self.pair_numbers(chosen.item(),rejected.item(),ref,loss.item(),z.item()))
            del chosen,rejected,loss,z
            label_count += good.supervised_tokens+bad.supervised_tokens
            token_count += len(good.ids)+len(bad.ids)
            peak_logit_payload = max(peak_logit_payload,c["selective_logits_bytes"]+r["selective_logits_bytes"])
        if any(p.grad is not None for _,p in self.frozen) or any(p.grad is None for _,p in self.adapter):
            raise ValueError("DPO gradients escaped LoRA or did not reach it")
        self.scaler.unscale_(self.optimizer)
        gradient = torch.nn.utils.clip_grad_norm_([p for _,p in self.adapter],1.0,error_if_nonfinite=True).item()
        if not math.isfinite(gradient) or gradient<=0:
            raise FloatingPointError("Missing or nonfinite DPO gradient")
        self.scaler.step(self.optimizer)
        self.scaler.update()
        samples.append(self.runner.sample())
        return {
            **summary(observations),"examples":num,"assistant_labels":label_count,"input_tokens":token_count,
            "gradient_norm_unscaled":gradient,"lr":LR,"scale_before":scale,"scale_after":self.scaler.get_scale(),
            "skipped":self.scaler.get_scale()<scale,"phase_samples":len(samples),
            "elapsed_seconds":time.perf_counter()-start,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes":torch.cuda.max_memory_reserved(),
            "min_sampled_gpu_free_bytes":min(v["gpu_free_bytes"] for v in samples),
            "max_sampled_rss_bytes":max(v["rss_bytes"] for v in samples),
            "max_two_logits_payload_bytes":peak_logit_payload,
        }
