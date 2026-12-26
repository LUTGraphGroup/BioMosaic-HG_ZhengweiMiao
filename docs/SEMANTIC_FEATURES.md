# 真实初始生物语义特征

特征生成不使用药物--疾病标签，原始特征在训练中默认冻结。缺失实体使用零向量、
`observed_mask` 和可学习的类型回退表示处理。每种节点经过独立投影，避免不同来源
向量被错误地视为同一特征空间。

| 节点类型 | 输入 | 编码器 | 维度 |
|---|---|---|---:|
| drug | 规范化分子结构/SMILES | Uni-Mol v1 | 512 |
| disease | 权威名称与生物医学描述 | SapBERT | 768 |
| gene | UniProt 对应蛋白质氨基酸序列 | ESM-2 t33 650M | 1280 |
| phenotype/pathway | HPO/疾病表型文本或 SMPDB、KEGG 通路文本 | SapBERT | 768 |

## 覆盖率

| 数据集 | drug | disease | gene | phenotype/pathway |
|---|---:|---:|---:|---:|
| OpenBioLink | 499/499 (1.0000) | 326/331 (0.9849) | 2911/2917 (0.9979) | 1530/1547 (0.9890) |
| PrimeKG | 1366/1507 (0.9064) | 1125/1125 (1.0000) | 7147/7477 (0.9559) | 3911/3911 (1.0000) |
| BioKG | 2016/2142 (0.9412) | 1780/1780 (1.0000) | 21921/21931 (0.9995) | 1231/1276 (0.9647) |

BioKG 的通路语义来自混合命名空间：`SMP*` 对应 SMPDB，`hsaNNNNN` 与
`mapNNNNN` 对应 KEGG PATHWAY。最终通路矩阵中，药物--通路边语义覆盖率为
0.9676，疾病--通路边语义覆盖率为 0.9983。

## 特征文件 SHA-256

| 数据集/文件 | SHA-256 |
|---|---|
| OpenBioLink/drug_features.npz | `d14fd9b9c482ff2778169e860311b218977764246ff01bc6ba89a13c74bbe57d` |
| OpenBioLink/disease_features.npz | `4c2017188ce902a293ef0e4566ac9cec2b5ac1fe080af3f787b3afe7d02aadd6` |
| OpenBioLink/gene_features.npz | `78a2a397adadf06a5d8e400baedc9dd42017dc0503c6ef20da8e546bda79ac17` |
| OpenBioLink/phenotype_features.npz | `3ca5c89a1ec38eacb80951b50ee5443fecedfb702992697543cc5ea2aa6293b3` |
| PrimeKG/drug_features.npz | `ac965f1fbcd783dc1a11734974cd03aeb994f6f6b170c0ba7abbd0f32a2883d1` |
| PrimeKG/disease_features.npz | `750d273078b0137a3b7238a6b6b7e6635a24f21e2da7c74d819cdf18f181001e` |
| PrimeKG/gene_features.npz | `85fc9444d7a585fd90674ddbb8b7ff82bf5e2aa21247d7196d6c42440621d1b6` |
| PrimeKG/phenotype_features.npz | `940411fdedc0e898a836d4617d019c0e3eef1656103665d66a514326d5f967c4` |
| BioKG/drug_features.npz | `91fdddd2664fb50bb3d3cc29eaffd804e563a8ec70acc927ea5f3dc1b27204d4` |
| BioKG/disease_features.npz | `71e61984962e8eee36c9b51cfd05a52f899f7fa65507248a1c038dffda099768` |
| BioKG/gene_features.npz | `877e488c1da3ee188534aa785b6d5ade310a92bcb8df0ef9d09760d7330ad5c8` |
| BioKG/pathway_features.npz | `41d5896ac66ed14b6bdb9e63a5d49a511751a30d496b22fbc52883b2160695ae` |

每个数据集的 `SEMANTIC_FEATURE_AUDIT.json` 还记录编码器版本、来源清单哈希、
观测掩码覆盖率和无标签泄漏声明。`verify_release.py` 会重新计算文件哈希并与审计
记录核对。

