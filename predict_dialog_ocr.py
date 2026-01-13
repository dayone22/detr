import argparse
import torch
import numpy as np
from pathlib import Path
from models import build_model
from PIL import Image, ImageDraw, ImageFont
import os
import json  # 新增：用于导出结果
from datasets.coco import make_coco_transforms
from manga_ocr import MangaOcr

def get_args_parser():
    from main import get_args_parser as get_main_args_parser
    # 1. 直接获取 main.py 定义好的完整解析器
    parser = get_main_args_parser()
    
    # 2. 只添加 main.py 中不存在的新参数
    # 注意：不要再添加 --coco_path 或 --output_dir，它们已经存在于 parser 中了
    parser.add_argument('--conf_threshold', default=0.5, type=float, help='检测置信度阈值')
    parser.add_argument('--rel_threshold', default=0.2, type=float, help='关系匹配置信度阈值')
    # 默认指向 AutoDL 安装后的 Noto 字体路径
    parser.add_argument('--font_path', default='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', type=str)
    
    return parser

def rescale_bboxes(out_bbox, size):
    img_w, img_h = size
    x_c, y_c, w, h = out_bbox.unbind(1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)]
    b = torch.stack(b, dim=1)
    return b * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)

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
        rel_scores = outputs['pred_rels'].softmax(-1)[0, :, :, 1].cpu()

        body_queries = [i for i in range(100) if probas[i].max() > args.conf_threshold and probas[i].argmax() == 1]
        text_queries = [i for i in range(100) if probas[i].max() > args.conf_threshold and probas[i].argmax() == 2]

        # 3. OCR 识别与关系绑定
        final_results = [] # 用于保存 JSON 的结构化数据
        text_to_content = {}
        
        for t_idx in text_queries:
            box = bboxes_scaled[t_idx].numpy().astype(int)
            crop_box = (max(0, box[0]-5), max(0, box[1]-5), min(w, box[2]+5), min(h, box[3]+5))
            text_patch = image_raw.crop(crop_box)
            text_str = mocr(text_patch)
            text_to_content[t_idx] = text_str

            # 寻找对应的 Speaker
            best_s, best_b = -1, -1
            for b_idx in body_queries:
                score = rel_scores[t_idx, b_idx].item()
                if score > best_s:
                    best_s, best_b = score, b_idx
            
            # 记录结果（即便没连上角色，OCR 内容也要保留）
            speaker_box = bboxes_scaled[best_b].tolist() if best_s > args.rel_threshold else None
            final_results.append({
                "text_box": bboxes_scaled[t_idx].tolist(),
                "text_content": text_str,
                "rel_score": best_s,
                "speaker_id": int(best_b) if best_s > args.rel_threshold else None,
                "speaker_box": speaker_box
            })

        # 4. 可视化绘制
        draw = ImageDraw.Draw(image_raw)
        try:
            font = ImageFont.truetype(args.font_path, 20)
        except:
            print(f"Warning: Font not found at {args.font_path}, using default.")
            font = ImageFont.load_default()

        for res in final_results:
            t_b = res["text_box"]
            draw.rectangle(t_b, outline="red", width=3)
            draw.text((t_b[0], t_b[1]-25), res["text_content"], fill="red", font=font)
            
            if res["speaker_box"]:
                s_b = res["speaker_box"]
                draw.rectangle(s_b, outline="green", width=3)
                # 画连线
                t_center = ((t_b[0]+t_b[2])/2, (t_b[1]+t_b[3])/2)
                s_center = ((s_b[0]+s_b[2])/2, (s_b[1]+s_b[3])/2)
                draw.line([t_center, s_center], fill="blue", width=2)

        # 5. 保存图片与 JSON
        image_raw.save(output_dir / f"vis_{img_name}")
        with open(output_dir / f"data_{img_name}.json", "w", encoding="utf-8") as f:
            json.dump(final_results, f, ensure_ascii=False, indent=4)
        
        print(f"Done: {img_name}")

if __name__ == '__main__':
    parser = get_args_parser()
    args = parser.parse_args()
    args.lr_backbone = 0
    main(args)