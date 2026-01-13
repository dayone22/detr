import os
import json
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from util import box_ops
from models import build_model
import argparse

def get_args_parser():
    import argparse
    # 1. 引入 main.py 中的完整参数定义逻辑
    from main import get_args_parser as get_main_args_parser
    parser = get_main_args_parser()
    
    # 2. 检查并添加你自定义的 --data_path 参数
    # 因为 main.py 默认通常使用 --coco_path，为了让你之前的命令不报错，我们手动加上这个别名
    parser.add_argument('--data_path', type=str, help='测试集路径 (含annotations)')
    return parser

    # parser = argparse.ArgumentParser('DETR Manga109 Evaluation', add_help=False)
    # parser.add_argument('--data_path', type=str, required=True, help='测试集路径 (含annotations)')
    # parser.add_argument('--resume', type=str, required=True, help='训练好的.pth权重路径')
    # parser.add_argument('--device', default='cuda', help='device to use for training / testing')
    # # 这里的参数需要与你训练时保持一致
    # parser.add_argument('--backbone', default='resnet50', type=str)
    # parser.add_argument('--dataset_file', default='coco')
    # parser.add_argument('--num_queries', default=100, type=int)
    # parser.add_argument('--aux_loss', action='store_true')
    # parser.add_argument('--masks', action='store_false')
    # parser.add_argument('--dilation', action='store_true')
    # parser.add_argument('--position_embedding', default='sine', type=str)
    # parser.add_argument('--hidden_dim', default=256, type=int)
    # parser.add_argument('--nheads', default=8, type=int)
    # parser.add_argument('--dec_layers', default=6, type=int)
    # parser.add_argument('--enc_layers', default=6, type=int)
    # parser.add_argument('--dim_feedforward', default=2048, type=int)
    # parser.add_argument('--dropout', default=0.1, type=float)
    # return parser

@torch.no_grad()
def evaluate():
    parser = get_args_parser()
    args = parser.parse_args()

    # 3. 核心修复：强制关闭 backbone 的训练模式
    # 即使 main.py 有默认值，手动设为 0 可以确保不会触发 backbone.py 里的训练逻辑
    args.lr_backbone = 0
    args.masks = False # 除非你真的要跑分割
    
    # 4. 路径兼容性处理
    # 如果你在命令行用了 --data_path，我们把它赋值给 coco_path 供后续逻辑使用
    if hasattr(args, 'data_path') and args.data_path:
        args.coco_path = args.data_path
    
    device = torch.device(args.device)

    # 1. 加载模型
    model, _, _ = build_model(args)
    checkpoint = torch.load(args.resume, map_location='cpu')
    model.load_state_dict(checkpoint['model'], strict=False)
    model.to(device)
    model.eval()

    # 2. 加载测试集标注
    ann_path = os.path.join(args.data_path, 'annotations/instances_test2017.json')
    with open(ann_path, 'r') as f:
        coco_data = json.load(f)

    # 建立 图片ID -> 标注/关系的索引
#     img_id_to_anns = {}
#     for ann in coco_data['annotations']:
#         img_id_to_anns.setdefault(ann['image_id'], []).append(ann)
    
#     img_id_to_rels = {}
#     for rel in coco_data.get('relations', []):
#         # 记录真实关系：(text_ann_id, body_ann_id)
#         img_id_to_rels.setdefault(coco_data['annotations'][rel['subject_id']-1]['image_id'], []).append(
#             (rel['subject_id'], rel['object_id'])
#         )
    # --- 修改后的索引建立逻辑 ---
    # 1. 建立 ann_id -> annotation 对象的映射
    ann_id_map = {ann['id']: ann for ann in coco_data['annotations']}
    
    # 2. 建立 图片ID -> 标注的索引
    img_id_to_anns = {}
    for ann in coco_data['annotations']:
        img_id_to_anns.setdefault(ann['image_id'], []).append(ann)
    
    # 3. 建立 图片ID -> 关系的索引 (修复 IndexError)
    img_id_to_rels = {}
    for rel in coco_data.get('relations', []):
        sub_id = rel['subject_id']
        obj_id = rel['object_id']
        
        # 通过映射表安全获取标注对象
        if sub_id in ann_id_map:
            target_img_id = ann_id_map[sub_id]['image_id']
            img_id_to_rels.setdefault(target_img_id, []).append((sub_id, obj_id))

    # 3. 开始评估
    model_recall_at_text = []
    dist_recall_at_text = []
    
    from datasets.coco import make_coco_transforms
    transform = make_coco_transforms('val')

    print("Starting evaluation...")
    for img_info in tqdm(coco_data['images']):
        img_id = img_info['id']
        if img_id not in img_id_to_rels: continue # 跳过没有关系的图片
        
        # 加载图片
        img_path = os.path.join(args.data_path, 'test2017', img_info['file_name'])
        from PIL import Image
        img_raw = Image.open(img_path).convert("RGB")
        w, h = img_raw.size
        img_tensor, _ = transform(img_raw, None)
        img_tensor = img_tensor.unsqueeze(0).to(device)

        # 模型推理
        outputs = model(img_tensor)
        
        # 获取预测结果 (取100个Query)
        pred_logits = outputs['pred_logits'][0].softmax(-1)
        pred_boxes = outputs['pred_boxes'][0] # [cx, cy, w, h] 归一化格式
        pred_rels = outputs['pred_rels'][0].softmax(-1)[:, :, 1] # 获取“属于”类别的分数 [100, 100]

        # 筛选有效的预测框 (非背景)
        # 这里我们分别找出预测为 Body (1) 和 Text (2) 的 Query
        body_indices = torch.where(pred_logits.argmax(-1) == 1)[0].cpu().numpy()
        text_indices = torch.where(pred_logits.argmax(-1) == 2)[0].cpu().numpy()
        
        if len(text_indices) == 0 or len(body_indices) == 0:
            model_recall_at_text.append(0)
            dist_recall_at_text.append(0)
            continue

        # 获取真值
        gt_rels = img_id_to_rels[img_id]
        gt_anns = img_id_to_anns[img_id]
        num_gt_text = len([a for a in gt_anns if a['category_id'] == 2])

        # --- 评估核心逻辑 ---
        # 1. 建立预测 Query 到 GT Annotation 的匹配情况 (IoU > 0.5)
        query_to_gt = {} # query_idx -> ann_id
        for q_idx in range(100):
            q_box = box_ops.box_cxcywh_to_xyxy(pred_boxes[q_idx].cpu())
            # 还原到原始坐标
            q_box = q_box * torch.tensor([w, h, w, h], dtype=torch.float32)
            
            best_iou = 0.5
            best_ann_id = -1
            for ann in gt_anns:
                gt_box = torch.tensor(ann['bbox']) # [x, y, w, h]
                # gt_box_xyxy = box_ops.box_xywh_to_xyxy(gt_box)
                
                # 提取 [x_min, y_min, w, h]
                x_min, y_min, w_val, h_val = gt_box
                # 转换为 [x_min, y_min, x_max, y_max]
                gt_box_xyxy = torch.tensor([x_min, y_min, x_min + w_val, y_min + h_val], dtype=torch.float32)
                
                # iou = box_ops.box_iou(q_box.unsqueeze(0), gt_box_xyxy.unsqueeze(0))[0][0].item()
                # 确保 q_box 和 gt_box_xyxy 都是 [1, 4] 的形状，并且在同一个设备上
                iou = box_ops.box_iou(q_box.unsqueeze(0), gt_box_xyxy.unsqueeze(0).to(q_box.device))[0][0].item()
                
                if iou > best_iou:
                    best_iou = iou
                    best_ann_id = ann['id']
            query_to_gt[q_idx] = best_ann_id

        # --- 策略 A: 基于模型关系分数 (Model-based) ---
        model_candidates = []
        for t_idx in text_indices:
            for b_idx in body_indices:
                score = pred_rels[t_idx, b_idx].item()
                model_candidates.append((score, t_idx, b_idx))
        
        # 按分数排序，取前 N 个 (N = 该页文本数)
        model_candidates.sort(key=lambda x: x[0], reverse=True)
        top_n_model = model_candidates[:num_gt_text]
        
        correct_model = 0
        for _, t_idx, b_idx in top_n_model:
            t_gt = query_to_gt[t_idx]
            b_gt = query_to_gt[b_idx]
            if (t_gt, b_gt) in gt_rels:
                correct_model += 1
        model_recall_at_text.append(correct_model / max(num_gt_text, 1))

        # --- 策略 B: 基于中心点最短距离 (Distance-based) ---
        dist_candidates = []
        for t_idx in text_indices:
            t_box = pred_boxes[t_idx].cpu().numpy() # [cx, cy, w, h]
            best_dist = float('inf')
            best_b_idx = -1
            for b_idx in body_indices:
                b_box = pred_boxes[b_idx].cpu().numpy()
                # 计算中心点欧氏距离
                dist = np.sqrt((t_box[0]-b_box[0])**2 + (t_box[1]-b_box[1])**2)
                if dist < best_dist:
                    best_dist = dist
                    best_b_idx = b_idx
            # 距离越短，排名越靠前（用负距离作为排序分）
            dist_candidates.append((-best_dist, t_idx, best_b_idx))
            
        dist_candidates.sort(key=lambda x: x[0], reverse=True)
        top_n_dist = dist_candidates[:num_gt_text]
        
        correct_dist = 0
        for _, t_idx, b_idx in top_n_dist:
            t_gt = query_to_gt[t_idx]
            b_gt = query_to_gt[b_idx]
            if (t_gt, b_gt) in gt_rels:
                correct_dist += 1
        dist_recall_at_text.append(correct_dist / max(num_gt_text, 1))

    print("\n" + "="*30)
    print(f"Final Results on Test Set:")
    print(f"Model Recall@#text:    {np.mean(model_recall_at_text)*100:.2f}%")
    print(f"Distance Recall@#text: {np.mean(dist_recall_at_text)*100:.2f}%")
    print("="*30)

if __name__ == '__main__':
    evaluate()