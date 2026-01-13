import argparse
import random
import torch
import numpy as np
from pathlib import Path
from models import build_model
from PIL import Image
import os
import cv2
from datasets.coco import make_coco_transforms

def get_args_parser():
    from main import get_args_parser as get_main_args_parser
    # 直接获取 main.py 定义好的完整解析器
    parser = get_main_args_parser()
    
    # 不要再 add_argument('--coco_path')，因为它在 main.py 里已经有了
    # 我们只需要添加 main.py 里没有的自定义参数
    parser.add_argument('--conf_threshold', default=0.7, type=float, help='检测框置信度阈值')
    parser.add_argument('--rel_threshold', default=0.5, type=float, help='关系匹配置信度阈值')
    
    return parser

def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=1)

def rescale_bboxes(out_bbox, size):
    img_w, img_h = size
    b = box_cxcywh_to_xyxy(out_bbox)
    b = b * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)
    return b

CLASSES = ['N/A', 'body', 'text']

def main(args):
    device = torch.device(args.device)
    
    # 加载模型
    model, _, _ = build_model(args)
    checkpoint = torch.load(args.resume, map_location='cuda')
    # 使用 strict=False 加载，因为推理不需要某些训练状态
    model.load_state_dict(checkpoint['model'], strict=False)
    model.to(device)
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    transform = make_coco_transforms("val")
    
    # 确保 coco_path 存在
    if not os.path.exists(args.coco_path):
        print(f"Error: 路径 {args.coco_path} 不存在")
        return

    image_file_path = [f for f in os.listdir(args.coco_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    for image_item in image_file_path:
        print(f"Inference: {image_item}")
        image_path = os.path.join(args.coco_path, image_item)
        image_raw = Image.open(image_path).convert("RGB")
        w, h = image_raw.size
        
        img_tensor, _ = transform(image_raw, None)
        img_tensor = img_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(img_tensor)
        
        # 1. 提取检测结果
        probas = outputs['pred_logits'].softmax(-1)[0, :, :-1]
        bboxes_scaled = rescale_bboxes(outputs['pred_boxes'][0].cpu(), (w, h))
        
        # 2. 提取关系得分 [100, 100]
        # pred_rels 形状为 [batch, 100, 100, 2]，索引 1 为 "belongs_to"
        rel_scores = outputs['pred_rels'].softmax(-1)[0, :, :, 1].cpu()

        # 准备 OpenCV 画布
        img_cv2 = cv2.cvtColor(np.array(image_raw), cv2.COLOR_RGB2BGR)

        # 筛选有效的 Body 和 Text 索引
        body_queries = []
        text_queries = []
        
        for i in range(100):
            score = probas[i].max()
            label = probas[i].argmax()
            if score > args.conf_threshold:
                if label == 1: # Body
                    body_queries.append(i)
                elif label == 2: # Text
                    text_queries.append(i)

        # 3. 为每个 Text 寻找得分最高的 Body
        matched_pairs = []
        for t_idx in text_queries:
            if len(body_queries) == 0: break
            
            best_rel_score = -1
            best_b_idx = -1
            
            for b_idx in body_queries:
                r_score = rel_scores[t_idx, b_idx].item()
                if r_score > best_rel_score:
                    best_rel_score = r_score
                    best_b_idx = b_idx
            
            if best_rel_score > args.rel_threshold:
                matched_pairs.append((t_idx, best_b_idx, best_rel_score))

        # 4. 绘图
        # 画出检测框
        for idx in body_queries + text_queries:
            box = bboxes_scaled[idx].numpy().astype(int)
            label_id = probas[idx].argmax()
            color = (0, 255, 0) if label_id == 1 else (0, 0, 255) # Body绿，Text红
            cv2.rectangle(img_cv2, (box[0], box[1]), (box[2], box[3]), color, 2)
            
            txt = f"{CLASSES[label_id]} {probas[idx].max():.2f}"
            cv2.putText(img_cv2, txt, (box[0], box[1] - 5), 0, 0.5, color, 1)

        # 画出关系连线
        for t_idx, b_idx, r_score in matched_pairs:
            t_box = bboxes_scaled[t_idx].numpy()
            b_box = bboxes_scaled[b_idx].numpy()
            
            t_center = (int((t_box[0] + t_box[2]) / 2), int((t_box[1] + t_box[3]) / 2))
            b_center = (int((b_box[0] + b_box[2]) / 2), int((b_box[1] + b_box[3]) / 2))
            
            cv2.line(img_cv2, t_center, b_center, (255, 0, 0), 2)
            mid_point = (int((t_center[0] + b_center[0]) / 2), int((t_center[1] + b_center[1]) / 2))
            cv2.putText(img_cv2, f"rel:{r_score:.2f}", mid_point, 0, 0.4, (255, 255, 0), 1)

        save_path = os.path.join(args.output_dir, image_item)
        cv2.imwrite(save_path, img_cv2)
        print(f"Result saved to: {save_path}")

if __name__ == '__main__':
    parser = get_args_parser()
    args = parser.parse_args()
    # 强制设置推理必要的关键参数以防报错
    args.lr_backbone = 0
    args.masks = False
    main(args)