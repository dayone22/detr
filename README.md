# 关于pth文件
python detr_adapt_manga109_classes.py

# 命令行
python main.py --coco_path "AAA_dataset/manga109_coco" --epoch 20 --lr=1e-4 --batch_size=8 --num_workers=4 --output_dir="AAA_output" --resume="AAA_preprocessing/detr-r50_2.pth"

python main.py --coco_path "AAA_dataset/manga109_coco" --epoch 20 --lr=1e-4 --batch_size=8 --num_workers=4 --output_dir="AAA_output" --resume="AAA_preprocessing/detr-r50_3.pth"

# 登录xshell
ssh root@connect.nmb1.seetacloud.com 24956

# 数据集预处理
## 自定义原路径 + 比例9:1:0 + 输出到指定目录
python AAA_preprocessing/manga109_to_coco.py AAA_dataset/manga109 \
  --src_images AAA_dataset/manga109/Manga109_released_2023_12_07/images \
  --src_annotations AAA_dataset/manga109/Manga109_released_2023_12_07/annotations \
  -r 0.9 0.1 0 \
  -o AAA_dataset/manga109_coco
## manga109dialog数据集预处理
python AAA_preprocessing/manga109_dialog_to_coco.py
## manga109dialog数据集预处理+角色聚类
python AAA_preprocessing/manga109_dialog_to_coco_reid.py
## manga109dialog数据集预处理+角色聚类+画格检测
python AAA_preprocessing/manga109_dialog_to_coco_reid_frame.py
检查：python AAA_dataset/check_coco_annotations_frame.py

# 训练
## detr+关系头
python main.py --coco_path "AAA_dataset/manga109_coco_enhanced" --epoch 20 --lr=1e-4 --batch_size=8 --num_workers=4 --output_dir="AAA_output" --resume="AAA_preprocessing/detr-r50_3.pth"
CUDA out of memory
python main.py --coco_path "AAA_dataset/manga109_coco_enhanced" --epoch 20 --lr=1e-4 --batch_size=2 --num_workers=4 --output_dir="AAA_output" --resume="AAA_preprocessing/detr-r50_3.pth"
## detr+关系头+角色聚类
python main.py --coco_path AAA_dataset/manga109_coco_reid_enhanced --epochs 20 --lr 1e-4 --lr_backbone 1e-5 --batch_size 2 --num_workers 4 --output_dir AAA_output --resume AAA_preprocessing/detr-r50_3.pth
### 断点续训
python main.py --resume AAA_output/checkpoint.pth --output_dir AAA_output_new_loss --epochs 20 ... (其他参数)
python main.py --coco_path AAA_dataset/manga109_coco_reid_enhanced --resume AAA_output/checkpoint.pth --epochs 50 --lr 5e-5 --batch_size 2 --num_workers 4 --output_dir AAA_output
## detr+关系头+角色聚类+画格检测
python main.py --coco_path AAA_dataset/manga109_coco_reid_enhanced_frame --epochs 50 --lr 1e-4 --lr_backbone 1e-5 --batch_size 2 --num_workers 4 --output_dir AAA_output --resume AAA_preprocessing/detr-r50_4.pth

# 查看训练可视化
https://modelers.csdn.net/6826ab97606a8318e856acc9.html?spm=1001.2101.3001.6650.3&utm_medium=distribute.pc_relevant.none-task-blog-2%7Edefault%7Ebaidujs_baidulandingword%7Eactivity-3-137739254-blog-143949292.235%5Ev43%5Epc_blog_bottom_relevance_base7&depth_1-utm_source=distribute.pc_relevant.none-task-blog-2%7Edefault%7Ebaidujs_baidulandingword%7Eactivity-3-137739254-blog-143949292.235%5Ev43%5Epc_blog_bottom_relevance_base7&utm_relevant_index=5
https://blog.csdn.net/Trisyp/article/details/139640965?spm=1001.2101.3001.6650.5&utm_medium=distribute.pc_relevant.none-task-blog-2%7Edefault%7EBlogCommendFromBaidu%7ERate-5-139640965-blog-143949292.235%5Ev43%5Epc_blog_bottom_relevance_base7&depth_1-utm_source=distribute.pc_relevant.none-task-blog-2%7Edefault%7EBlogCommendFromBaidu%7ERate-5-139640965-blog-143949292.235%5Ev43%5Epc_blog_bottom_relevance_base7&utm_relevant_index=9
python util/plot_utils.py

python AAA_preprocessing/log_to_csv.py
python AAA_preprocessing/csv_to_fig.py

https://blog.csdn.net/gitblog_00750/article/details/152108899

# 推理
https://2048ai.net/680755fcc7c7e505d34a94af.html?spm=1001.2101.3001.6650.14&utm_medium=distribute.pc_relevant.none-task-blog-2%7Edefault%7EBlogCommendFromBaidu%7Eactivity-14-125654021-blog-128607844.235%5Ev43%5Epc_blog_bottom_relevance_base7&depth_1-utm_source=distribute.pc_relevant.none-task-blog-2%7Edefault%7EBlogCommendFromBaidu%7Eactivity-14-125654021-blog-128607844.235%5Ev43%5Epc_blog_bottom_relevance_base7&utm_relevant_index=19
https://blog.csdn.net/ahhhhhh520/article/details/119520114?login=from_csdn
python predict_detr.py --backbone resnet50 --coco_path AAA_dataset/predict --output_dir AAA_output/predict_output --resume AAA_output/checkpoint.pth

python predict_dialog.py \
    --coco_path AAA_dataset/predict \
    --resume AAA_output/checkpoint.pth \
    --output_dir AAA_output/predict_output \
    --conf_threshold 0.6 \
    --rel_threshold 0.1

你可以在不重新训练的情况下，通过微调 predict_dialog.py 的启动参数来增加连线。
• 降低 rel_threshold：你目前设置的是 0.4。如果模型对某些长距离连线只有 0.2 或 0.3的把握，它们就会被过滤掉。尝试将其降至 0.1 或 0.15 观察效果。
• 降低 conf_threshold：如果角色（body）或文本（text）本身的检测分数就只有 0.55，而你的门槛是 0.6，那么这个物体被过滤后，与之相关的连线自然也就消失了。尝试降至 0.3 - 0.5。

python predict_dialog_ocr_cluster.py \
  --coco_path AAA_dataset/manga109_coco_reid_enhanced/val2017 \
  --output_dir AAA_output/predict_output \
  --resume AAA_output/checkpoint.pth
  
python predict_dialog_ocr_cluster_frame.py \
  --coco_path AAA_dataset/predict \
  --output_dir AAA_output/predict_output \
  --resume AAA_output/checkpoint.pth \
  --conf_threshold 0.5

# 评估
python evaluate_dialog.py \
    --data_path AAA_dataset/manga109_coco_enhanced/ \
    --resume AAA_output/checkpoint.pth \
    --num_queries 100
==============================
Final Results on Test Set:
Model Recall@#text:    51.93%
Distance Recall@#text: 38.25%
==============================

python evaluate_all_metrics.py \
    --data_path AAA_dataset/manga109_coco_reid_enhanced \
    --resume AAA_output/checkpoint.pth \
    --num_queries 100 \
    --rel_threshold 0.5 \
    --device cuda

python evaluate_all_metrics.py \
    --data_path AAA_dataset/manga109_coco_reid_enhanced_frame \
    --resume AAA_output/checkpoint.pth \
    --num_queries 100 \
    --device cuda
# ocr
pip install manga-ocr pillow
source /etc/network_turbo

python predict_dialog_ocr.py \
    --coco_path AAA_dataset/predict \
    --resume AAA_output/checkpoint.pth \
    --output_dir AAA_output/predict_ocr_output \
    --font_path /usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc \
    --conf_threshold 0.5 \
    --rel_threshold 0.1
python predict_dialog_ocr_cluster.py \
    --coco_path AAA_dataset/predict \
    --resume AAA_output/checkpoint.pth \
    --output_dir AAA_output/predict_ocr__cluster_output \
    --font_path /usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc \
    --conf_threshold 0.5 \
    --rel_threshold 0.1 \
    --clu_threshold 0.8
    

Accumulating evaluation results...
DONE (t=0.83s).
IoU metric: bbox
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.565
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.893
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.620
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.099
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.401
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.674
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.058
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.455
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.655
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.140
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.523
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.757

==================== Character Relation Results ====================
  spk_r_text          : 1.00%
  spk_dist_r_text     : 0.68%
  clu_p1              : 70.59%
  clu_ami             : 13.04%
  clu_nmi             : 17.98%
====================================================================

Training time 15:20:02

============================================================
FINAL EVALUATION REPORT
============================================================
  R@20        :  70.72%
  R@50        :  93.10%
  R@100       : 102.51%
  R@text      :  61.41%
  Dist_R@text :  46.81%
------------------------------------------------------------
Character Clustering (P@1):  72.78%
------------------------------------------------------------
0.1          |     2.88% |     3.11% | 
0.2          |     4.51% |     5.36% | 
0.3          |     7.49% |     9.78% | 
0.4          |    10.66% |    15.05% | 
0.5          |    13.77% |    20.83% | 
0.6          |    19.52% |    29.51% | 
0.7          |    25.89% |    39.42% | 
0.8          |    33.30% |    50.09% | 
0.9          |    38.53% |    59.62% | ⭐ BEST
-> Hard samples debug plot saved to: AAA_output/hard_samples_debug.png

IoU metric: bbox
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.598
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.888
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.637
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.029
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.198
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.680
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.067
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.537
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.678
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.045
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.281
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.755

==================== Character Relation Results ====================
  spk_r_text          : 0.93%
  spk_dist_r_text     : 0.93%
  clu_p1              : 70.11%
  clu_ami             : 12.99%
  clu_nmi             : 18.54%
====================================================================

============================================================
FINAL EVALUATION REPORT
============================================================
  R@20        :  61.31%
  R@50        :  80.33%
  R@100       :  87.82%
  R@text      :  53.74%
  Dist_R@text :  40.56%
------------------------------------------------------------
Character Clustering (P@1):  68.79%
------------------------------------------------------------
0.1          |     2.70% |     2.87% | 
0.2          |     4.38% |     5.24% | 
0.3          |     7.66% |     9.69% | 
0.4          |    11.37% |    15.61% | 
0.5          |    16.29% |    23.51% | 
0.6          |    22.44% |    33.18% | 
0.7          |    29.09% |    43.41% | 
0.8          |    35.26% |    52.86% | 
0.9          |    39.30% |    61.44% | ⭐ BEST
-> Hard samples debug plot saved to: AAA_output/hard_samples_debug.png