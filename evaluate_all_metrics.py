import os
import json
import torch
import numpy as np
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont
import argparse

# 基础工具
from util import box_ops
from models import build_model
from datasets.coco import make_coco_transforms
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# 聚类相关
from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score
from scipy.sparse.csgraph import connected_components
import matplotlib.pyplot as plt

def get_args_parser():
    from main import get_args_parser as get_main_args_parser
    parser = get_main_args_parser()
    parser.add_argument('--data_path', type=str, required=True, help='测试集根路径')
    parser.add_argument('--clu_thresholds', nargs='+', type=float, default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], help='尝试的聚类阈值列表')
    return parser

@torch.no_grad()
def evaluate():
    parser = get_args_parser()
    args = parser.parse_args()
    args.masks = False
    device = torch.device(args.device)

    # 1. 初始化模型
    model, _, _ = build_model(args)
    checkpoint = torch.load(args.resume, map_location='cpu')
    model.load_state_dict(checkpoint['model'], strict=False)
    model.to(device)
    model.eval()

    # 2. 初始化数据
    ann_path = os.path.join(args.data_path, 'annotations/instances_test2017.json')
    coco_gt = COCO(ann_path)
    with open(ann_path, 'r') as f:
        full_data = json.load(f)
    
    ann_id_map = {ann['id']: ann for ann in full_data['annotations']}
    img_id_to_speaker_rels = {}
    for rel in full_data.get('relations', []):
        img_id = ann_id_map[rel['subject_id']]['image_id']
        if rel.get('category_id', 1) == 1: 
            img_id_to_speaker_rels.setdefault(img_id, []).append((rel['subject_id'], rel['object_id']))

    # --- 统计与 Debug 容器 ---
    sgg_metrics = {'R@20': [], 'R@50': [], 'R@100': [], 'R@text': [], 'Dist_R@text': []}
    cluster_results = {t: {'AMI': [], 'NMI': []} for t in args.clu_thresholds}
    p1_metrics = []
    all_similarities, all_pos_similarities, all_neg_similarities = [], [], []
    
    # 记录难样本：(sim, img_path, box_i, box_j)
    hard_pos_list = [] # 相似度低但同人
    hard_neg_list = [] # 相似度高但异人

    transform = make_coco_transforms('val')

    print(f"Starting Evaluation on {len(coco_gt.getImgIds())} images...")
    for img_id in tqdm(coco_gt.getImgIds()):
        img_info = coco_gt.loadImgs(img_id)[0]
        gt_anns = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=img_id))
        img_path = os.path.join(args.data_path, 'test2017', img_info['file_name'])
        img_raw = Image.open(img_path).convert("RGB")
        w, h = img_raw.size
        img_tensor, _ = transform(img_raw, None)
        img_tensor = img_tensor.unsqueeze(0).to(device)

        outputs = model(img_tensor)
        pred_logits = outputs['pred_logits'][0].softmax(-1)
        pred_boxes = outputs['pred_boxes'][0]
        pred_rels_speaker = outputs['pred_rels_speaker'][0].softmax(-1)[:, :, 1]
        pred_rels_cluster = outputs['pred_rels_cluster'][0].softmax(-1)[:, :, 1]

        body_qs = torch.where(pred_logits.argmax(-1) == 1)[0].cpu().tolist()
        text_qs = torch.where(pred_logits.argmax(-1) == 2)[0].cpu().tolist()
        
        query_to_gt, query_to_char_id, query_to_box = {}, {}, {}
        for q in (body_qs + text_qs):
            q_box = box_ops.box_cxcywh_to_xyxy(pred_boxes[q].cpu()) * torch.tensor([w, h, w, h])
            query_to_box[q] = q_box.tolist() # 存储像素坐标用于裁切
            best_iou, best_id, best_char = 0.5, -1, -1
            for ann in gt_anns:
                x, y, bw, bh = ann['bbox']
                gt_box = torch.tensor([x, y, x + bw, y + bh])
                iou = box_ops.box_iou(q_box.unsqueeze(0), gt_box.unsqueeze(0))[0][0].item()
                if iou > best_iou:
                    best_iou, best_id, best_char = iou, ann['id'], ann.get('character_id', -1)
            query_to_gt[q], query_to_char_id[q] = best_id, best_char

        # --- B. 说话人指标 ---
        gt_spk = img_id_to_speaker_rels.get(img_id, [])
        if gt_spk and text_qs and body_qs:
            all_pairs = [(pred_rels_speaker[t, b].item(), t, b) for t in text_qs for b in body_qs]
            all_pairs.sort(key=lambda x: x[0], reverse=True)
            for K in [20, 50, 100]:
                hits = sum(1 for _, t, b in all_pairs[:K] if (query_to_gt.get(t), query_to_gt.get(b)) in gt_spk)
                sgg_metrics[f'R@{K}'].append(hits / len(gt_spk))
            
            correct_text, correct_dist = 0, 0
            for t_q in text_qs:
                if query_to_gt.get(t_q) == -1: continue
                target_bodies = [rel[1] for rel in gt_spk if rel[0] == query_to_gt[t_q]]
                if not target_bodies: continue
                best_b_q = body_qs[torch.argmax(pred_rels_speaker[t_q, body_qs]).item()]
                if query_to_gt.get(best_b_q) in target_bodies: correct_text += 1
                t_pos = pred_boxes[t_q, :2].cpu().numpy()
                dist_idx = np.argmin([np.linalg.norm(t_pos - pred_boxes[b_q, :2].cpu().numpy()) for b_q in body_qs])
                if query_to_gt.get(body_qs[dist_idx]) in target_bodies: correct_dist += 1
            sgg_metrics['R@text'].append(correct_text / len(gt_spk))
            sgg_metrics['Dist_R@text'].append(correct_dist / len(gt_spk))

        # --- C. 角色聚类指标与难样本收集 ---
        matched_bodies = [q for q in body_qs if query_to_char_id.get(q, -1) != -1]
        if len(matched_bodies) >= 2:
            p1_hits = 0
            for b_q in matched_bodies:
                scores = pred_rels_cluster[b_q].clone()
                scores[b_q] = -1
                if query_to_char_id[b_q] == query_to_char_id.get(torch.argmax(scores).item()): p1_hits += 1
            p1_metrics.append(p1_hits / len(matched_bodies))

            sub_matrix = pred_rels_cluster[matched_bodies][:, matched_bodies].cpu().numpy()
            labels_true = [query_to_char_id[q] for q in matched_bodies]
            iu = np.triu_indices(len(matched_bodies), k=1)
            pair_sims = sub_matrix[iu]
            all_similarities.extend(pair_sims)

            for idx, (row, col) in enumerate(zip(iu[0], iu[1])):
                sim = pair_sims[idx]
                box_i, box_j = query_to_box[matched_bodies[row]], query_to_box[matched_bodies[col]]
                if labels_true[row] == labels_true[col]:
                    all_pos_similarities.append(sim)
                    if sim < 0.4: hard_pos_list.append((sim, img_path, box_i, box_j)) # 同人但低分
                else:
                    all_neg_similarities.append(sim)
                    if sim > 0.6: hard_neg_list.append((sim, img_path, box_i, box_j)) # 异人但高分

            for t in args.clu_thresholds:
                adj = (sub_matrix > t).astype(int)
                _, labels_pred = connected_components(adj, directed=False)
                cluster_results[t]['AMI'].append(adjusted_mutual_info_score(labels_true, labels_pred))
                cluster_results[t]['NMI'].append(normalized_mutual_info_score(labels_true, labels_pred))

    # --- 最终汇总 ---
    print("\n" + "="*60)
    print("FINAL EVALUATION REPORT")
    print("="*60)
    for k in ['R@20', 'R@50', 'R@100', 'R@text', 'Dist_R@text']:
        if sgg_metrics[k]: print(f"  {k:12}: {np.mean(sgg_metrics[k])*100:6.2f}%")
    
    print("-" * 60)
    print(f"Character Clustering (P@1): {np.mean(p1_metrics)*100:6.2f}%")
    print("-" * 60)
    
    ami_list = [np.mean(cluster_results[t]['AMI']) * 100 for t in args.clu_thresholds]
    max_ami = max(ami_list) if ami_list else -1
    for t, m_ami in zip(args.clu_thresholds, ami_list):
        m_nmi = np.mean(cluster_results[t]['NMI']) * 100
        tag = "⭐ BEST" if (m_ami == max_ami and m_ami > 0) else ""
        print(f"{t:<12} | {m_ami:8.2f}% | {m_nmi:8.2f}% | {tag}")
    best_t = args.clu_thresholds[np.argmax(ami_list)] if ami_list else 0.5

    # --- 绘图逻辑 1: 相似度分布 ---
    if all_similarities:
        plt.figure(figsize=(10, 6))
        if all_neg_similarities:
            plt.hist(all_neg_similarities, bins=50, alpha=0.5, label='Diff Char (Neg)', color='red', density=True)
        if all_pos_similarities:
            plt.hist(all_pos_similarities, bins=50, alpha=0.7, label='Same Char (Pos)', color='green', density=True)
        plt.axvline(x=best_t, color='blue', linestyle='--', label=f'Best Threshold ({best_t})')
        plt.title(f'Similarity Distribution (Epoch {checkpoint.get("epoch", "??")})')
        plt.xlabel('Similarity Score')
        plt.ylabel('Density')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        output_image = 'AAA_output/similarities_analysis.png'
        os.makedirs(os.path.dirname(output_image), exist_ok=True)
        plt.savefig(output_image, dpi=200)
        plt.close()

    # --- 绘图逻辑 2: 难样本分析 ---
    draw_hard_samples(hard_pos_list, hard_neg_list, 'AAA_output/hard_samples_debug.png')

def draw_hard_samples(hard_pos, hard_neg, save_path, num_per_row=5):
    """ 筛选并绘制难样本典型 """
    hard_pos.sort(key=lambda x: x[0]) # 找最不像的同人
    hard_neg.sort(key=lambda x: x[0], reverse=True) # 找最像的异人
    
    samples = [('Hard Pos (Same but Low Similarity)', hard_pos[:num_per_row]), 
               ('Hard Neg (Different but High Similarity)', hard_neg[:num_per_row])]
    
    unit_size = 150 
    canvas = Image.new('RGB', (unit_size * 2 * num_per_row + 100, unit_size * 2 + 150), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    
    curr_y = 50
    for title, data_list in samples:
        draw.text((20, curr_y - 30), title, fill=(0,0,0))
        for i, (sim, path, box_i, box_j) in enumerate(data_list):
            try:
                img = Image.open(path).convert('RGB')
                crop_i = img.crop(box_i).resize((unit_size, unit_size))
                crop_j = img.crop(box_j).resize((unit_size, unit_size))
                start_x = 20 + i * (unit_size * 2 + 10)
                canvas.paste(crop_i, (start_x, curr_y))
                canvas.paste(crop_j, (start_x + unit_size, curr_y))
                draw.text((start_x + 30, curr_y + unit_size + 5), f"Sim: {sim:.2f}", fill=(255,0,0))
            except Exception: continue
        curr_y += unit_size + 80

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path)
    print(f"-> Hard samples debug plot saved to: {save_path}")

if __name__ == '__main__':
    evaluate()