# Attribution and release status

Adam Djaroud licenses the original SQLForge code and documentation he owns under MIT. This grant excludes third-party artifacts, including Spider, Qwen and third-party dependencies. The owner has authorized distribution of the project's computed evaluation aggregates. [MIT License](../LICENSE)

- **Spider.** Tao Yu et al., *Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task*, EMNLP 2018. The local dataset README identified the train and dev distributions. Redistribution rights for the underlying datasets and databases were unresolved from that local documentation. The repository includes project-generated database-level aggregate counts, without database names, examples, schemas, SQL, or original data. [Paper](https://aclanthology.org/D18-1425/) · [Dataset project](https://yale-lily.github.io/spider)
- **Qwen.** The historical base was Qwen2.5-Coder-0.5B-Instruct at revision `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`. The locally cached license notice identified Apache License 2.0. No upstream checkpoint, tokenizer or adapter is distributed here. [Pinned model card and files](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/tree/ea3f2471cf1b1f0db85067f1ef93848e38e88c25)
- **Methods.** SQLForge implements and evaluates established methods. [LoRA, Hu et al.](https://arxiv.org/abs/2106.09685) · [DPO, Rafailov et al.](https://arxiv.org/abs/2305.18290) · [GRPO, Shao et al.](https://arxiv.org/abs/2402.03300)
- **Frameworks.** The historical research used PyTorch, Transformers, PEFT, Accelerate and safetensors. No framework implementation is vendored into the candidate. [Pinned environment](REPRODUCIBILITY.md)

The included source files were traced to the local SQLForge review archive. The versioned derivatives preserve selected experiment logic and remove private inputs or entry points. [Source provenance](../results/source-map.json)
