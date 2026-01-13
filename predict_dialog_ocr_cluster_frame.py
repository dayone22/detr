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
from scipy.sparse.csgraph import connected_components
from collections import defaultdict, deque
from functools import cmp_to_key

def get_args_parser():
    from main import get_args_parser as get_main_args_parser
    parser = get_main_args_parser()
    parser.add_argument('--conf_threshold', default=0.5, type=float, help='检测置信度阈值')
    parser.add_argument('--rel_threshold', default=0.2, type=float, help='关系匹配置信度阈值')
    parser.add_argument('--clu_threshold', default=0.8, type=float, help='角色聚类判定阈值')
    parser.add_argument('--iou_threshold', default=0.7, type=float, help='画格去重的IoU阈值 (大吃小)')
    parser.add_argument('--font_path', default='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', type=str)
    return parser

def rescale_bboxes(out_bbox, size):
    img_w, img_h = size
    x_c, y_c, w, h = out_bbox.unbind(1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)]
    b = torch.stack(b, dim=1)
    return b * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)

def get_color_palette(n):
    import colorsys
    hues = np.linspace(0, 1, n + 1)
    colors = [tuple([int(x * 255) for x in colorsys.hsv_to_rgb(h, 0.8, 0.9)]) for h in hues[:-1]]
    return colors

def get_ioa(box_a, box_b):
    """计算 Intersection over Area of Box A (A 被 B 包含的比例)"""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    return inter_area / area_a if area_a > 0 else 0

# =========================================================
#  新增：画格去重 NMS (Area-based)
# =========================================================
def calculate_iou(box_a, box_b):
    """计算两个框的 IoU"""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    if inter_area == 0: return 0
    
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    
    union_area = area_a + area_b - inter_area
    if union_area == 0: return 0
    return inter_area / union_area

def nms_frames_by_area(frame_indices, bboxes, threshold=0.7):
    """
    按面积从大到小保留画格，剔除重叠度超过 threshold 的小画格。
    """
    if not frame_indices:
        return []

    # 1. 收集信息：(area, index, box)
    frame_info = []
    for idx in frame_indices:
        box = bboxes[idx].tolist()
        area = (box[2] - box[0]) * (box[3] - box[1])
        frame_info.append({'idx': idx, 'area': area, 'box': box})

    # 2. 按面积降序排列 (保留最大的)
    frame_info.sort(key=lambda x: x['area'], reverse=True)

    keep_indices = []
    
    while frame_info:
        # 取出当前最大的框
        current = frame_info.pop(0)
        keep_indices.append(current['idx'])
        
        # 过滤剩余的框
        next_frames = []
        for other in frame_info:
            iou = calculate_iou(current['box'], other['box'])
            # 如果重叠小于阈值，则保留；否则(重叠大)就丢弃(因为它比current小)
            if iou < threshold:
                next_frames.append(other)
        
        frame_info = next_frames

    return keep_indices

# =========================================================
#  文本排序器
# =========================================================
class TextSorter:
    def __init__(self, text_results):
        self.text_results = text_results

    def compare(self, tid_a, tid_b):
        box_a = self.text_results[tid_a]['box']
        box_b = self.text_results[tid_b]['box']
        
        x_min_overlap = max(box_a[0], box_b[0])
        x_max_overlap = min(box_a[2], box_b[2])
        overlap_w = max(0, x_max_overlap - x_min_overlap)
        
        width_a = box_a[2] - box_a[0]
        width_b = box_b[2] - box_b[0]
        min_width = min(width_a, width_b)
        
        # 同一列判定：重叠宽度 > 较窄宽度的30%
        is_same_column = (overlap_w > 0.3 * min_width)
        
        if is_same_column:
            # 同一列：上先下后
            center_y_a = (box_a[1] + box_a[3]) / 2
            center_y_b = (box_b[1] + box_b[3]) / 2
            return center_y_a - center_y_b
        else:
            # 不同列：右先左后
            center_x_a = (box_a[0] + box_a[2]) / 2
            center_x_b = (box_b[0] + box_b[2]) / 2
            return center_x_b - center_x_a 

# =========================================================
#  画格拓扑排序
# =========================================================
# ... (其他 import 保持不变)
class MangaPanelSorter:
    def __init__(self, boxes, width, height):
        self.boxes = boxes
        self.n = len(boxes)
        self.width = width
        self.height = height
        self.adj = defaultdict(list)
        self.in_degree = {i: 0 for i in range(self.n)}

    def get_shrunk_box(self, idx, ratio=0.95):
        """模拟腐蚀"""
        x1, y1, x2, y2 = self.boxes[idx]
        w, h = x2 - x1, y2 - y1
        cx, cy = x1 + w/2, y1 + h/2
        nw, nh = w * ratio, h * ratio
        return [cx - nw/2, cy - nh/2, cx + nw/2, cy + nh/2]

    def is_strictly_above(self, i, j):
        bi = self.get_shrunk_box(i)
        bj = self.get_shrunk_box(j)
        return bi[3] < bj[1]

    def is_strictly_right(self, i, j):
        bi = self.get_shrunk_box(i)
        bj = self.get_shrunk_box(j)
        return bi[0] > bj[2]

    def is_horizontally_adjacent(self, i, j):
        """
        判断 i 和 j 是否属于“并排”关系（即使有重叠）。
        条件：它们在 Y 轴上的投影重叠度很高（说明在同一行）。
        """
        bi = self.boxes[i]
        bj = self.boxes[j]
        
        y_min_overlap = max(bi[1], bj[1])
        y_max_overlap = min(bi[3], bj[3])
        overlap_h = max(0, y_max_overlap - y_min_overlap)
        
        height_i = bi[3] - bi[1]
        height_j = bj[3] - bj[1]
        min_height = min(height_i, height_j)
        
        # 如果垂直重叠超过较短框高度的 50%，认为它们是并排的（同一行/同一层）
        if min_height > 0 and (overlap_h / min_height) > 0.5:
            return True
        return False

    def resolve_ambiguity(self, i, j):
        # ... (保持原来的 resolve_ambiguity 代码不变) ...
        # 为了节省篇幅，这里复用上一版代码中的 resolve_ambiguity 逻辑
        bi = self.get_shrunk_box(i)
        bj = self.get_shrunk_box(j)
        
        has_h_cut = False
        if bi[3] < bj[1]: 
            gap_y1, gap_y2 = bi[3], bj[1]
            overlap_count = 0
            for k in range(self.n):
                if k == i or k == j: continue
                bk = self.get_shrunk_box(k)
                if bk[1] < gap_y2 and bk[3] > gap_y1:
                    overlap_count += 1
            if overlap_count == 0: has_h_cut = True
        
        has_v_cut = False
        if bj[0] > bi[2]: 
            gap_x1, gap_x2 = bi[2], bj[0]
            overlap_count = 0
            for k in range(self.n):
                if k == i or k == j: continue
                bk = self.get_shrunk_box(k)
                if bk[0] < gap_x2 and bk[2] > gap_x1:
                    overlap_count += 1
            if overlap_count == 0: has_v_cut = True
        
        if has_h_cut and not has_v_cut: return True
        if has_v_cut and not has_h_cut: return False
        
        x_overlap = max(0, min(bi[2], bj[2]) - max(bi[0], bj[0]))
        y_overlap = max(0, min(bi[3], bj[3]) - max(bi[1], bj[1]))
        return x_overlap > y_overlap

    def build_graph(self):
        for i in range(self.n):
            for j in range(self.n):
                if i == j: continue
                
                is_above = self.is_strictly_above(i, j)
                is_right = self.is_strictly_right(i, j)
                j_is_above = self.is_strictly_above(j, i)
                j_is_right = self.is_strictly_right(j, i)
                
                edge = False
                
                # Case 1: 严格上下 (i 在上)
                if is_above and not j_is_right: 
                    edge = True
                
                # Case 2: 严格左右 (i 在右)
                elif is_right and not j_is_above: 
                    edge = True
                
                # Case 3: 歧义 (i 左上, j 右下)
                elif is_above and j_is_right:
                    if self.resolve_ambiguity(i, j): edge = True
                
                # --- 新增 Case 4: 并排重叠 (模糊左右) ---
                # 如果前三种情况都没命中（因为有重叠），但它们高度重合（并排）
                # 则强制按中心点 X 坐标排序：右 -> 左
                if not edge:
                    if self.is_horizontally_adjacent(i, j):
                        center_x_i = (self.boxes[i][0] + self.boxes[i][2]) / 2
                        center_x_j = (self.boxes[j][0] + self.boxes[j][2]) / 2
                        # 如果 i 在 j 右边，且没有被 Case 1/3 判定为上下关系
                        # 我们就认为 i 应该先于 j
                        if center_x_i > center_x_j:
                            # 还需要防止矛盾：如果 j 实际上严格在 i 上方 (Case 1 反向)，这步不能加
                            if not j_is_above: 
                                edge = True

                if edge:
                    self.adj[i].append(j)
                    self.in_degree[j] += 1

    def sort(self):
        # ... (sort 保持不变) ...
        if self.n == 0: return []
        self.build_graph()
        queue = deque([i for i in range(self.n) if self.in_degree[i] == 0])
        sorted_indices = []
        while queue:
            candidates = sorted(list(queue), key=lambda idx: (self.boxes[idx][1], -self.boxes[idx][0]))
            u = candidates[0]
            queue.remove(u)
            sorted_indices.append(u)
            for v in self.adj[u]:
                self.in_degree[v] -= 1
                if self.in_degree[v] == 0:
                    queue.append(v)
        if len(sorted_indices) < self.n:
            remaining = set(range(self.n)) - set(sorted_indices)
            rem_list = sorted(list(remaining), key=lambda idx: (self.boxes[idx][1], -self.boxes[idx][0]))
            sorted_indices.extend(rem_list)
        return sorted_indices

# =========================================================
#  主程序
# =========================================================
def main(args):
    device = torch.device(args.device)
    
    # 1. 模型加载
    model, _, _ = build_model(args)
    if args.resume:
        print(f"Loading checkpoint from {args.resume}...")
        checkpoint = torch.load(args.resume, map_location='cuda')
        model.load_state_dict(checkpoint['model'], strict=False)
    else:
        print("[Warning] No checkpoint provided!")
        
    model.to(device)
    model.eval()

    print("Loading Manga-OCR...")
    mocr = MangaOcr()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    transform = make_coco_transforms("val")
    
    img_files = []
    print(f"Scanning for images in: {args.coco_path}")
    if os.path.isfile(args.coco_path):
        img_files = [args.coco_path]
    else:
        for root, dirs, files in os.walk(args.coco_path):
            for f in files:
                if f.lower().endswith(('.jpg', '.png', '.jpeg', '.webp')):
                    img_files.append(os.path.join(root, f))
    
    if not img_files:
        print("No images found.")
        return
    print(f"Found {len(img_files)} images.")

    for img_path in img_files:
        rel_path = os.path.relpath(img_path, args.coco_path) if os.path.isdir(args.coco_path) else os.path.basename(img_path)
        print(f"Processing: {rel_path}")
        
        try:
            image_raw = Image.open(img_path).convert("RGB")
        except:
            continue
            
        w, h = image_raw.size
        img_tensor, _ = transform(image_raw, None)
        img_tensor = img_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(img_tensor)
        
        probas = outputs['pred_logits'].softmax(-1)[0, :, :-1]
        bboxes_scaled = rescale_bboxes(outputs['pred_boxes'][0].cpu(), (w, h))
        rel_scores = outputs['pred_rels_speaker'].softmax(-1)[0, :, :, 1].cpu()
        clu_scores = outputs['pred_rels_cluster'].softmax(-1)[0, :, :, 1].cpu()

        body_queries = [i for i in range(args.num_queries) if probas[i].max() > args.conf_threshold and probas[i].argmax() == 1]
        text_queries = [i for i in range(args.num_queries) if probas[i].max() > args.conf_threshold and probas[i].argmax() == 2]
        raw_frame_queries = [i for i in range(args.num_queries) if probas[i].max() > args.conf_threshold and probas[i].argmax() == 3]

        # --- 修改点：应用 NMS 去除重叠小框 ---
        frame_queries = nms_frames_by_area(raw_frame_queries, bboxes_scaled, threshold=args.iou_threshold)
        
        print(f"  Frames: {len(raw_frame_queries)} -> NMS -> {len(frame_queries)}")

        # 角色聚类
        q_to_char_id = {}
        if len(body_queries) > 0:
            sub_scores = clu_scores[body_queries][:, body_queries].numpy()
            adj = np.zeros_like(sub_scores)
            for i in range(len(body_queries)):
                top_k_indices = np.argsort(sub_scores[i])[-3:]
                for j in top_k_indices:
                    if sub_scores[i, j] > args.clu_threshold and i != j:
                        adj[i, j] = 1
                        adj[j, i] = 1 
            n_components, labels = connected_components(adj, directed=False)
            for i, b_idx in enumerate(body_queries):
                q_to_char_id[b_idx] = int(labels[i])
            palette = get_color_palette(n_components)
        else:
            palette = []

        # 文本 OCR
        text_results = {} 
        for t_idx in text_queries:
            box = bboxes_scaled[t_idx].numpy().astype(int)
            crop_box = (max(0, box[0]-5), max(0, box[1]-5), min(w, box[2]+5), min(h, box[3]+5))
            try:
                text_patch = image_raw.crop(crop_box)
                text_str = mocr(text_patch)
            except:
                text_str = ""

            best_s, best_b = -1, -1
            for b_idx in body_queries:
                score = rel_scores[t_idx, b_idx].item()
                if score > best_s:
                    best_s, best_b = score, b_idx
            
            speaker_cid = None
            if best_s > args.rel_threshold and best_b in q_to_char_id:
                speaker_cid = q_to_char_id[best_b]
            
            text_results[t_idx] = {
                "box": bboxes_scaled[t_idx].tolist(),
                "content": text_str,
                "speaker_char": speaker_cid,
                "speaker_idx": best_b if best_s > args.rel_threshold else None
            }

        # 画格排序 (先右后左)
        mid_x = w / 2
        frame_queries_right = [f for f in frame_queries if ((bboxes_scaled[f][0]+bboxes_scaled[f][2])/2) > mid_x]
        frame_queries_left = [f for f in frame_queries if ((bboxes_scaled[f][0]+bboxes_scaled[f][2])/2) <= mid_x]

        right_boxes = [bboxes_scaled[f].tolist() for f in frame_queries_right]
        sorter_r = MangaPanelSorter(right_boxes, w, h)
        indices_r = sorter_r.sort()
        sorted_queries_r = [frame_queries_right[i] for i in indices_r]
        
        left_boxes = [bboxes_scaled[f].tolist() for f in frame_queries_left]
        sorter_l = MangaPanelSorter(left_boxes, w, h)
        indices_l = sorter_l.sort()
        sorted_queries_l = [frame_queries_left[i] for i in indices_l]
        
        sorted_frame_queries = sorted_queries_r + sorted_queries_l

        # 文本分配
        panel_to_texts = defaultdict(list)
        unassigned_texts = []
        for t_idx in text_queries:
            t_box = bboxes_scaled[t_idx].tolist()
            best_ioa = 0
            best_f_idx = -1
            # 注意：frame_queries 已经是去重后的，所以文本只会匹配到保留下来的大框
            for f_idx in frame_queries:
                f_box = bboxes_scaled[f_idx].tolist()
                ioa = get_ioa(t_box, f_box)
                if ioa > best_ioa:
                    best_ioa = ioa
                    best_f_idx = f_idx
            if best_ioa > 0.05:
                panel_to_texts[best_f_idx].append(t_idx)
            else:
                unassigned_texts.append(t_idx)

        txt_sorter = TextSorter(text_results)
        
        safe_name = rel_path.replace("/", "_").replace("\\", "_")
        transcript_lines = [f"Transcript: {rel_path}\n" + "="*40 + "\n"]
        
        for rank, f_idx in enumerate(sorted_frame_queries):
            transcript_lines.append(f"[Panel {rank+1}]")
            texts = panel_to_texts[f_idx]
            texts.sort(key=cmp_to_key(txt_sorter.compare))
            for t_idx in texts:
                info = text_results[t_idx]
                spk = f"Char_{info['speaker_char']}" if info['speaker_char'] is not None else "Unknown"
                transcript_lines.append(f"  {spk}: {info['content']}")
            transcript_lines.append("")

        if unassigned_texts:
            transcript_lines.append("[Outside Panels]")
            unassigned_texts.sort(key=cmp_to_key(txt_sorter.compare))
            for t_idx in unassigned_texts:
                info = text_results[t_idx]
                spk = f"Char_{info['speaker_char']}" if info['speaker_char'] is not None else "Unknown"
                transcript_lines.append(f"  {spk}: {info['content']}")

        with open(output_dir / f"{os.path.splitext(safe_name)[0]}.txt", 'w', encoding='utf-8') as f:
            f.write("\n".join(transcript_lines))

        # 绘图
        draw = ImageDraw.Draw(image_raw)
        try:
            font = ImageFont.truetype(args.font_path, 20)
            large_font = ImageFont.truetype(args.font_path, 30)
        except:
            font = ImageFont.load_default()
            large_font = ImageFont.load_default()

        for rank, f_idx in enumerate(sorted_frame_queries):
            box = bboxes_scaled[f_idx].tolist()
            draw.rectangle(box, outline="blue", width=5)
            draw.text((box[0], box[1]), f"#{rank+1}", fill="blue", font=large_font)

        for b_idx in body_queries:
            cid = q_to_char_id.get(b_idx, 0)
            color = palette[cid] if len(palette) > 0 and cid < len(palette) else (0,255,0)
            box = bboxes_scaled[b_idx].tolist()
            draw.rectangle(box, outline=color, width=4)
            draw.text((box[0], box[1]-20), f"C{cid}", fill=color, font=font)

        for t_idx, info in text_results.items():
            draw.rectangle(info['box'], outline="red", width=3)
            if info['speaker_idx'] is not None:
                s_idx = info['speaker_idx']
                s_box = bboxes_scaled[s_idx].tolist()
                t_c = ((info['box'][0]+info['box'][2])/2, (info['box'][1]+info['box'][3])/2)
                s_c = ((s_box[0]+s_box[2])/2, (s_box[1]+s_box[3])/2)
                draw.line([t_c, s_c], fill="magenta", width=3)

        image_raw.save(output_dir / f"vis_{safe_name}")
        print(f"Saved: vis_{safe_name}")

if __name__ == '__main__':
    parser = get_args_parser()
    args = parser.parse_args()
    args.lr_backbone = 0 
    main(args)