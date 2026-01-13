import argparse
import torch
import numpy as np
from pathlib import Path
from models import build_model
from PIL import Image, ImageDraw, ImageFont
import os
import json
from datasets.coco import make_coco_transforms
from manga_ocr import MangaOcr
from scipy.sparse.csgraph import connected_components # 新增：用于处理聚类连通分量

def get_args_parser():
    from main import get_args_parser as get_main_args_parser
    parser = get_main_args_parser()
    parser.add_argument('--conf_threshold', default=0.5, type=float, help='检测置信度阈值')
    parser.add_argument('--rel_threshold', default=0.2, type=float, help='关系匹配置信度阈值')
    parser.add_argument('--clu_threshold', default=0.5, type=float, help='角色聚类判定阈值') # 新增聚类阈值
    parser.add_argument('--font_path', default='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', type=str)
    return parser

def rescale_bboxes(out_bbox, size):
    img_w, img_h = size
    x_c, y_c, w, h = out_bbox.unbind(1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)]
    b = torch.stack(b, dim=1)
    return b * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)

# 新增：生成随机颜色池用于区分不同角色
def get_color_palette(n):
    import colorsys
    hues = np.linspace(0, 1, n + 1)
    colors = [tuple([int(x * 255) for x in colorsys.hsv_to_rgb(h, 0.8, 0.9)]) for h in hues[:-1]]
    return colors

def main(args):
    device = torch.device(args.device)
    
    # 1. 模型加载
    model, _, _ = build_model(args)
    checkpoint = torch.load(args.resume, map_location='cuda')
    model.load_state_dict(checkpoint['model'], strict=False)
    model.to(device)
    model.eval()

    # 2. 初始化 Manga-OCR
    print("Loading Manga-OCR...")
    mocr = MangaOcr()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    transform = make_coco_transforms("val")
    
    img_files = [f for f in os.listdir(args.coco_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    for img_name in img_files:
        img_path = os.path.join(args.coco_path, img_name)
        image_raw = Image.open(img_path).convert("RGB")
        w, h = image_raw.size
        
        img_tensor, _ = transform(image_raw, None)
        img_tensor = img_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(img_tensor)
        
        probas = outputs['pred_logits'].softmax(-1)[0, :, :-1]
        bboxes_scaled = rescale_bboxes(outputs['pred_boxes'][0].cpu(), (w, h))
        rel_scores = outputs['pred_rels_speaker'].softmax(-1)[0, :, :, 1].cpu() # 显式指定 speaker
        clu_scores = outputs['pred_rels_cluster'].softmax(-1)[0, :, :, 1].cpu() # 新增：获取聚类矩阵

        body_queries = [i for i in range(args.num_queries) if probas[i].max() > args.conf_threshold and probas[i].argmax() == 1]
        text_queries = [i for i in range(args.num_queries) if probas[i].max() > args.conf_threshold and probas[i].argmax() == 2]
        
        # --- 优化后的：角色聚类计算 ---
        q_to_char_id = {}
        if len(body_queries) > 0:
            # 1. 获取两两之间的相似度矩阵
            # [n_bodies, n_bodies]
            sub_scores = clu_scores[body_queries][:, body_queries].numpy()
            
            # --- 移动到这里的 DEBUG 打印 ---
            if len(body_queries) > 1:
                print(f"DEBUG: Max similarity in this image: {sub_scores.max():.4f}")
                print(f"DEBUG: Average similarity: {sub_scores.mean():.4f}")
            
            # 2. 更加严格的构图策略：
            # 只有当相似度 > clu_threshold，且 B 是 A 最像的前 3 个人之一时，才建立连线
            adj = np.zeros_like(sub_scores)
            for i in range(len(body_queries)):
                # 找到当前角色最像的前 K 个候选人
                top_k_indices = np.argsort(sub_scores[i])[-3:] # 取前 3 名
                for j in top_k_indices:
                    if sub_scores[i, j] > args.clu_threshold and i != j:
                        adj[i, j] = 1
                        adj[j, i] = 1 # 保证无向图对称性

            # 3. 计算连通分量
            n_components, labels = connected_components(adj, directed=False)
            
            for i, b_idx in enumerate(body_queries):
                q_to_char_id[b_idx] = int(labels[i])
            palette = get_color_palette(n_components)
        else:
            n_components = 0

        # 3. OCR 识别与关系绑定
        final_results = [] 
        for t_idx in text_queries:
            box = bboxes_scaled[t_idx].numpy().astype(int)
            crop_box = (max(0, box[0]-5), max(0, box[1]-5), min(w, box[2]+5), min(h, box[3]+5))
            text_patch = image_raw.crop(crop_box)
            text_str = mocr(text_patch)

            best_s, best_b = -1, -1
            for b_idx in body_queries:
                score = rel_scores[t_idx, b_idx].item()
                if score > best_s:
                    best_s, best_b = score, b_idx
            
            final_results.append({
                "text_box": bboxes_scaled[t_idx].tolist(),
                "text_content": text_str,
                "speaker_id": int(best_b) if best_s > args.rel_threshold else None,
                "speaker_char_group": q_to_char_id.get(best_b) if best_s > args.rel_threshold else None
            })

        # 4. 可视化绘制
        draw = ImageDraw.Draw(image_raw)
        try:
            font = ImageFont.truetype(args.font_path, 20)
        except:
            font = ImageFont.load_default()

        # 绘制 Body (聚类效果)
        for b_idx in body_queries:
            char_id = q_to_char_id[b_idx]
            color = palette[char_id]
            box = bboxes_scaled[b_idx].tolist()
            draw.rectangle(box, outline=color, width=4)
            draw.text((box[0], box[1]-25), f"Char #{char_id}", fill=color, font=font)

        # 绘制 Text & Speaker 连线
        for res in final_results:
            t_b = res["text_box"]
            draw.rectangle(t_b, outline="red", width=2)
            draw.text((t_b[0], t_b[1]-25), res["text_content"], fill="red", font=font)
            
            if res["speaker_id"] is not None:
                s_idx = res["speaker_id"]
                s_b = bboxes_scaled[s_idx].tolist()
                t_center = ((t_b[0]+t_b[2])/2, (t_b[1]+t_b[3])/2)
                s_center = ((s_b[0]+s_b[2])/2, (s_b[1]+s_b[3])/2)
                # 连线使用对应角色的颜色
                line_color = palette[q_to_char_id[s_idx]]
                draw.line([t_center, s_center], fill=line_color, width=3)

        # 5. 保存
        image_raw.save(output_dir / f"vis_cluster_{img_name}")
        print(f"Done: {img_name} | Found {n_components} characters")

if __name__ == '__main__':
    parser = get_args_parser()
    args = parser.parse_args()
    args.lr_backbone = 0 # 预测脚本不训练，设为0防止解析错误
    main(args)