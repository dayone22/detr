# 这段代码主要实现了对预训练权重文件在特定数据集（这里提到的 manga109 数据集，有 body 和 text 两类，加上背景共 3 类）下进行适应性调整。具体操作是修改预训练权重中与分类相关的参数维度，以适应新的类别数量，最后保存调整后的权重文件。
# DETR 模型分为两部分：①骨干网络（ResNet50）+ Transformer 编码器 / 解码器②分类头（class_embed）+ 回归头（bbox_embed）：分类头负责类别预测，回归头负责边界框坐标预测 —— 分类头的维度和类别数强相关，必须适配新任务；回归头维度是固定的（4 维，对应 x/y/w/h），因此无需调整。
import torch
pretrained_weights  = torch.load('detr-r50-e632da11.pth')

# manga109数据集，2类(body和text)
num_class = 4    # 类别数 + 1
# 其中num_class为类别数，网上很多教程说是类别数加一，但是笔者确实是填识别的类别数就行了，读者可以先按照我这样操作不行再改成类别数加一。
# https://modelers.csdn.net/6826ab97606a8318e856acc9.html?spm=1001.2101.3001.6650.3&utm_medium=distribute.pc_relevant.none-task-blog-2%7Edefault%7Ebaidujs_baidulandingword%7Eactivity-3-137739254-blog-143949292.235%5Ev43%5Epc_blog_bottom_relevance_base7&depth_1-utm_source=distribute.pc_relevant.none-task-blog-2%7Edefault%7Ebaidujs_baidulandingword%7Eactivity-3-137739254-blog-143949292.235%5Ev43%5Epc_blog_bottom_relevance_base7&utm_relevant_index=5
# 之前没有＋1没有测到text，这次加上重新试一下
pretrained_weights["model"]["class_embed.weight"].resize_(num_class+1, 256)
pretrained_weights["model"]["class_embed.bias"].resize_(num_class+1)
torch.save(pretrained_weights, "detr-r50_%d.pth"%num_class)
