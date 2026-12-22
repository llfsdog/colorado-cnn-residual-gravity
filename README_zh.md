# 最终稿与审稿回复代码整理版

本目录对应 `JSTARS_clean.docx` 与配套 `Response_to_Reviewers_clean.docx`，
整理日期为 2026-12-23。原始工程、结果目录和稿件均保留原样。

- [论文图表—代码对应表](docs/PAPER_CODE_MAP.md)：按最终稿的 11 张图、4 张表定位代码。
- [审稿意见—代码对应表](docs/REVIEWER_CODE_MAP.md)：覆盖 one-hot、空间划分、LSC、
  DNN-RTM 误差、MC Dropout、异方差、λ 扫描和高程核查。
- [运行顺序](docs/REPRODUCING.md)、[数据清单](data/README.md)、[依赖说明](docs/DEPENDENCIES.md)。
- [验证记录](docs/VALIDATION.md)与 `provenance/` 保存来源、校验和本次实际检查结果。

`reference_results/` 是小型参考结果，`splits/` 是 30 组实际固定划分。
原始重力点、大栅格、权重及 GrafLab/TGF/SIS 不在代码包内；输入清单记录衔接方式。
因此“代码整理完成”不等于“不带外部数据也能一键重跑全部论文”。

保留原实验设置：随机划分按各自子集归一化；blocked 用训练统计量；五个种子全部报告；
主文和回复信统一采用 one-hot。A–C 保留 6 个输入槽，D 使用 10 个，E 和 F 组使用 13 个。8 个地类通道保持 0/1，F3 将其一起置零。距离分箱、置换、物理正则化和不确定性分析采用同一编码。请为本版设置新的输出目录。
高程部分注明 H、H+ζ、MERIT_2160 的实际用途；条件性基准对照没有替换主文标签或重新训练 CNN。

服务器绝对路径已改为 `CRG_DATA`、`CRG_RESULTS` 等配置项。历史绘图文件名保留，
最终图号以对应表为准。最终排版含人工调整，现有绘图代码可重新生成计算图层，
不承诺逐像素还原 Word 中的全部排版。仓库地址：[llfsdog/colorado-cnn-residual-gravity](https://github.com/llfsdog/colorado-cnn-residual-gravity)。
