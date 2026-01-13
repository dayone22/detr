# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Train and eval functions used in main.py
"""
import math
import os
import sys
from typing import Iterable

import numpy as np
from scipy.sparse.csgraph import connected_components  # 新增：连通分量计算
from sklearn.metrics.cluster import adjusted_mutual_info_score, normalized_mutual_info_score  # 新增：聚类指标

import torch

import util.misc as utils
from datasets.coco_eval import CocoEvaluator
from datasets.panoptic_eval import PanopticEvaluator


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0):
    model.train()
    criterion.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict
        losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())

        loss_value = losses_reduced_scaled.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        optimizer.zero_grad()
        losses.backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()

        metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
        metric_logger.update(class_error=loss_dict_reduced['class_error'])
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model, criterion, postprocessors, data_loader, base_ds, device, output_dir):
    model.eval()
    criterion.eval()
    
    # --- 严格的动态 ID 获取逻辑 ---
    cat_ids = base_ds.getCatIds()
    cats = base_ds.loadCats(cat_ids)
    name_to_id = {cat['name']: cat['id'] for cat in cats}
    
    # 检查 'body' 键是否存在，不存在直接抛出异常
    if 'body' not in name_to_id:
        raise ValueError(f"CRITICAL ERROR: 'body' class not found in JSON categories! Found: {list(name_to_id.keys())}")
    if 'text' not in name_to_id:
        raise ValueError(f"CRITICAL ERROR: 'text' class not found in JSON categories! Found: {list(name_to_id.keys())}")
        
    body_id = name_to_id['body']
    text_id = name_to_id['text']
    
    print(f"\n" + "="*30)
    print(f"-> Target Classes Verified:")
    print(f"   Body ID: {body_id}")
    print(f"   Text ID: {text_id}")
    print("="*30 + "\n")
    # ------------------------------------

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessors.keys())
    coco_evaluator = CocoEvaluator(base_ds, iou_types)
    # coco_evaluator.coco_eval[iou_types[0]].params.iouThrs = [0, 0.1, 0.5, 0.75]
    
    # --- [关系指标容器] ---
    rel_stats_list = {
        'spk_r_text': [], 'spk_dist_r_text': [],
        'clu_p1': [], 'clu_ami': [], 'clu_nmi': []
    }

    # iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessors.keys())
    # coco_evaluator = CocoEvaluator(base_ds, iou_types)

    panoptic_evaluator = None
    if 'panoptic' in postprocessors.keys():
        panoptic_evaluator = PanopticEvaluator(
            data_loader.dataset.ann_file,
            data_loader.dataset.ann_folder,
            output_dir=os.path.join(output_dir, "panoptic_eval"),
        )

    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        metric_logger.update(loss=sum(loss_dict_reduced_scaled.values()),
                             **loss_dict_reduced_scaled,
                             **loss_dict_reduced_unscaled)
        metric_logger.update(class_error=loss_dict_reduced['class_error'])
        
        # --- 2. [新增：关系指标计算] ---
        # 逐图计算关系指标并存入 rel_stats_list
        # 注意：这里需要传入 matcher 获得的索引来对齐 Query 和 GT
        indices = criterion.matcher(outputs, targets)
        
        batch_rel_metrics = compute_rel_metrics_internal(outputs, targets, indices, body_id, text_id)
        
        # 1. 实时更新进度条显示的 log
        rel_log_now = {k: np.mean(v) for k, v in batch_rel_metrics.items() if len(v) > 0}
        if rel_log_now:
            metric_logger.update(**rel_log_now)

        # 2. 存入 list 供最后算全集平均值
        for k, v in batch_rel_metrics.items():
            rel_stats_list[k].extend(v)
        # --- [插入结束] ---
        
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessors['bbox'](outputs, orig_target_sizes)
        if 'segm' in postprocessors.keys():
            target_sizes = torch.stack([t["size"] for t in targets], dim=0)
            results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)
        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

        if panoptic_evaluator is not None:
            res_pano = postprocessors["panoptic"](outputs, target_sizes, orig_target_sizes)
            for i, target in enumerate(targets):
                image_id = target["image_id"].item()
                file_name = f"{image_id:012d}.png"
                res_pano[i]["image_id"] = image_id
                res_pano[i]["file_name"] = file_name

            panoptic_evaluator.update(res_pano)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()
    if panoptic_evaluator is not None:
        panoptic_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()
    panoptic_res = None
    if panoptic_evaluator is not None:
        panoptic_res = panoptic_evaluator.summarize()
    
    # 1. 获取基础统计（loss, class_error等）
    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    
    # 2. 汇总并打印关系指标
    print("\n" + "="*20 + " Character Relation Results " + "="*20)
    for k, v in rel_stats_list.items():
        if len(v) > 0:
            avg_val = np.mean(v)
            # 存入 stats 字典，这样 main.py 的汇总 log 才有数据
            stats[f'rel_{k}'] = avg_val 
            print(f"  {k:20}: {avg_val*100:.2f}%")
    print("="*68 + "\n")
            
    if coco_evaluator is not None:
        if 'bbox' in postprocessors.keys():
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in postprocessors.keys():
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()
    if panoptic_res is not None:
        stats['PQ_all'] = panoptic_res["All"]
        stats['PQ_th'] = panoptic_res["Things"]
        stats['PQ_st'] = panoptic_res["Stuff"]
   
    return stats, coco_evaluator

def compute_rel_metrics_internal(outputs, targets, indices, body_id, text_id):
    """
    内部辅助函数：计算当前 batch 的关系指标
    对齐了 evaluate_all_metrics.py 的逻辑，修复了 R@text 指标异常问题
    """
    batch_metrics = {k: [] for k in ['spk_r_text', 'spk_dist_r_text', 'clu_p1', 'clu_ami', 'clu_nmi']}
    
    pred_logits = outputs['pred_logits'].softmax(-1)
    pred_boxes = outputs['pred_boxes'] # [B, 100, 4] -> cx, cy, w, h (0-1 归一化)
    pred_spk = outputs['pred_rels_speaker'].softmax(-1)[..., 1]
    pred_clu = outputs['pred_rels_cluster'].softmax(-1)[..., 1]

    for i, (target, (src_idx, tgt_idx)) in enumerate(zip(targets, indices)):
        # 建立预测 Query 到 GT 的映射映射
        gt_to_query = {t.item(): s.item() for s, t in zip(src_idx, tgt_idx)}
        
        # 动态获取当前图片中预测为 Body 和 Text 的 Query 索引
        body_qs = torch.where(pred_logits[i].argmax(-1) == body_id)[0].cpu().tolist()
        text_qs = torch.where(pred_logits[i].argmax(-1) == text_id)[0].cpu().tolist()

        # 获取图片的原始宽高，用于距离计算的反归一化
        img_h, img_w = target['orig_size'].cpu().numpy()

        # --- Speaker 指标 (Recall@#text) ---
        if 'rels' in target and len(text_qs) > 0 and len(body_qs) > 0:
            gt_rels = target['rels'].cpu().numpy() 
            spk_gt = {(r[0], r[1]) for r in gt_rels if r[2] == 1} # label 1: speaking
            
            if len(spk_gt) > 0:
                correct_text = 0
                correct_dist = 0
                valid_text_count = 0 

                for t_q in text_qs:
                    # 只有当该文本 Query 匹配到了 GT 且该 GT 有说话人关系时才评估
                    t_gt_list = [k for k, v in gt_to_query.items() if v == t_q]
                    if not t_gt_list: continue
                    t_gt = t_gt_list[0]
                    
                    target_bodies = {r[1] for r in spk_gt if r[0] == t_gt}
                    if not target_bodies: continue
                    
                    valid_text_count += 1

                    # 1. Model-based: 基于概率预测
                    best_b_q = body_qs[torch.argmax(pred_spk[i, t_q, body_qs]).item()]
                    if gt_to_query.get(best_b_q) in target_bodies: 
                        correct_text += 1
                    
                    # 2. Distance-based: 反归一化后的物理欧式距离
                    t_pos = pred_boxes[i, t_q, :2].cpu().numpy() * [img_w, img_h]
                    b_positions = pred_boxes[i, body_qs, :2].cpu().numpy() * [img_w, img_h]
                    
                    dists = np.linalg.norm(b_positions - t_pos, axis=1)
                    dist_best_b_q = body_qs[np.argmin(dists)]
                    
                    if gt_to_query.get(dist_best_b_q) in target_bodies: 
                        correct_dist += 1
                
                # 仅当存在有效文本框时记录，避免分母为0
                if valid_text_count > 0:
                    batch_metrics['spk_r_text'].append(correct_text / valid_text_count)
                    batch_metrics['spk_dist_r_text'].append(correct_dist / valid_text_count)

        # --- Cluster 指标 (AMI/NMI) ---
        if 'character_ids' in target: # 注意这里对应你 DEBUG 打印的 key 名
            char_ids_gt = target['character_ids'].cpu().numpy()
            matched_qs = []
            matched_gts = []
            for gt_idx, q_idx in gt_to_query.items():
                # 只有匹配到的 Body 才参与聚类
                if q_idx in body_qs and char_ids_gt[gt_idx] != -1:
                    matched_qs.append(q_idx)
                    matched_gts.append(char_ids_gt[gt_idx])

            if len(matched_qs) >= 2:
                # P@1
                p1_hits = 0
                for idx, q in enumerate(matched_qs):
                    scores = pred_clu[i, q].clone()
                    scores[q] = -1 
                    # 只在 Body 候选 Query 中寻找最相似者
                    best_m = body_qs[torch.argmax(scores[body_qs]).item()]
                    
                    m_gt_list = [k for k, v in gt_to_query.items() if v == best_m]
                    if m_gt_list:
                        if char_ids_gt[m_gt_list[0]] == matched_gts[idx]:
                            p1_hits += 1
                
                batch_metrics['clu_p1'].append(p1_hits / len(matched_qs))

                # AMI/NMI
                adj = (pred_clu[i].cpu().numpy() > 0.5).astype(int)
                sub_adj = adj[matched_qs][:, matched_qs]
                _, labels_pred = connected_components(sub_adj, directed=False)
                batch_metrics['clu_ami'].append(adjusted_mutual_info_score(matched_gts, labels_pred))
                batch_metrics['clu_nmi'].append(normalized_mutual_info_score(matched_gts, labels_pred))

    return batch_metrics