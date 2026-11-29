# 图片向量模型
本目录的 mobilenetv2-12.onnx 为运行所需正式模型，不是临时测试文件。
来源：https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet
许可证：Apache-2.0，以来源仓库许可证为准。
文件 SHA-256：c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5

服务在内存中将输出切换到 GlobalAveragePool 层，提取1280维视觉特征并L2归一化。
原始文件不修改。该模型为ImageNet分类模型，不是车损专用模型，也不是CLIP图文模型。
向量仅用于视觉相似候选召回，不直接判断同图或欺诈。
部署到新机器后运行 python -m app.setup_retrieval 下载并验证模型；服务启动后不自动下载。
